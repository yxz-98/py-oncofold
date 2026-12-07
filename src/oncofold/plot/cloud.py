"""Visualize protein structure as a 3D cloud of residues."""

from collections.abc import Collection, Iterable, Sequence
from typing import Any

import numpy as np
import polars as pl
from matplotlib.axes import Axes

from ..adapters.interpro import Domain
from ..core import Structure
from .helpers import COLOR_REST, MUT_TIERS, _render_structure, _set_color_legend

CLOUD_NO_MUT_RADIUS = 1.0
CLOUD_MUT_RADIUS = (1.2, 2.8)  # Mutated CA sphere radius range scaled by `MUT_TIERS`

CLOUD_NO_MUT_TRANSPARENCY = 30
CLOUD_LEGEND_GRAY = "#cecece"
PIXEL_SIZE = 0.02  # Angstroms per pixel


def _cloud(
    structure: Structure,
    residues: set[int],
    mut_ranks: dict[int, int],
    domains: list[Domain],
    domain_colors: dict[str, str],
    ligand_atoms: pl.DataFrame,
    residue_colors: dict[str, tuple[dict[str, set[int]], str]],
    smr_pos: set[int] | None = None,
    label_residues: Collection[int] = (),
    show_legend: bool = True,
    legend_kws: dict[str, Any] | None = None,
    extra_cmds: Sequence[str] = (),
    post_view_cmds: Sequence[str] = (),
    ax: Axes | None = None,
) -> tuple[Axes, dict[int, tuple[float, float]]]:
    """Visualize protein structure as one CA sphere per residue, colored by domain.

    Mutated residues are drawn solid, with sphere radius representing mutation tier.
    Non-mutated residues are drawn with transparency.

    See `prot3d` for more details.

    Returns:
        The Axes and pixel positions of each `label_residues` CA.
    """
    chain = structure.chain
    if not residues:
        raise ValueError(f"No amino acid found in chain {chain!r}.")

    domain_cmds = [
        f"color #1/{chain}:{start}-{end}@CA {domain_colors[acc]}"
        for acc, _name, start, end in domains
    ]
    residue_cmds = [
        f"color #1/{chain}:{','.join(map(str, sorted(pos)))} {color} target a"
        for residues_by_chain, color in residue_colors.values()
        for chain, pos in residues_by_chain.items()
    ]

    # Build commands and render structure
    cmds = _cloud_cmds(chain=chain, residues=residues, domain_cmds=domain_cmds, mut_ranks=mut_ranks)
    cmds.extend(residue_cmds)  # Override residue colors

    # Calculate pixel size needed
    ca = structure.atoms.filter((pl.col("chain") == chain) & (pl.col("atom_name") == "CA"))
    extent = np.ptp(ca.select("x", "y", "z").to_numpy(), axis=0) + 2 * CLOUD_MUT_RADIUS[1]
    width = float(np.linalg.norm(extent)) / (0.95 * 0.98)
    pixel_size = max(PIXEL_SIZE, width / 5000)
    ax, probes = _render_structure(
        structure,
        cmds,
        smr_pos or set(),
        ligand_atoms,
        pixel_size=pixel_size,
        label_residues=label_residues,
        extra_cmds=extra_cmds,
        post_view_cmds=post_view_cmds,
        ax=ax,
    )

    # Scale legend swatch to match ChimeraX pixel size
    img_h, img_w = ax.images[-1].get_size()
    box = ax.get_window_extent()
    pt_per_px = min(box.width / img_w, box.height / img_h) * 72 / ax.figure.dpi
    pt_per_angstrom = pt_per_px / pixel_size

    # Build legend groups
    legend_groups: dict[str, list[tuple[str, str] | tuple[str, str, float]]] = {}
    if any(residue_colors):
        legend_groups[""] = [
            (color, label) for label, (_, color) in residue_colors.items() if label
        ]
    if domains:
        names = {acc: name for acc, name, *_ in domains}
        legend_groups["Domain"] = [(domain_colors[acc], name) for acc, name in names.items()]
    if residues & mut_ranks.keys():
        legend_groups["Mutations"] = [
            (CLOUD_LEGEND_GRAY, label, radius * pt_per_angstrom)
            for label, radius in [
                ("No mutation", CLOUD_NO_MUT_RADIUS),
                ("Low count", _compute_mut_radius(1)),
                ("Medium count", _compute_mut_radius((MUT_TIERS + 1) // 2)),
                ("High count", _compute_mut_radius(MUT_TIERS)),
            ]
        ]
    if show_legend and legend_groups:
        below = {"loc": "upper center", "bbox_to_anchor": (0.5, 0)}
        _set_color_legend(ax, legend_groups, horizontal=True, **(below | (legend_kws or {})))

    return ax, probes


def _cloud_cmds(
    chain: str,
    residues: set[int],
    mut_ranks: dict[int, int],
    domain_cmds: list[str] | None,
) -> list[str]:
    """Build ChimeraX commands of "cloud" mode in paint order.

    `chain` plotted in model `#1`.
    """

    def spec(positions: Iterable[int]) -> str:
        return f"#1/{chain}:{','.join(map(str, sorted(positions)))}@CA"

    cmds = [
        f"show #1/{chain}@CA atoms",
        f"style #1/{chain}@CA sphere",
        f"size #1/{chain}@CA atomRadius {CLOUD_NO_MUT_RADIUS}",
        f"color #1/{chain}@CA {COLOR_REST}",
        "lighting soft",
        "camera ortho",
    ]
    cmds.extend(domain_cmds or [])

    if mutated := (residues & mut_ranks.keys()):
        if no_mut := residues - mutated:
            cmds.append(f"transparency {spec(no_mut)} {CLOUD_NO_MUT_TRANSPARENCY} target a")
        for tier in sorted({mut_ranks[r] for r in mutated}):
            positions = [r for r in mutated if mut_ranks[r] == tier]
            cmds.append(f"size {spec(positions)} atomRadius {_compute_mut_radius(tier):.2f}")

    return cmds


def _compute_mut_radius(tier: int) -> float:
    """CA sphere radius of a mutation tier."""
    smallest, largest = CLOUD_MUT_RADIUS
    return (smallest**2 + (largest**2 - smallest**2) * (tier - 1) / (MUT_TIERS - 1)) ** 0.5
