"""Visualize protein structure as a 3D cloud of residues."""

from collections.abc import Iterable
from typing import Any

import polars as pl
from matplotlib.axes import Axes

from ..adapters.interpro import Domain
from ..core import Structure
from .helpers import (
    AMINO_ACIDS,
    COLOR_REST,
    MUT_TIERS,
    _domain_colors,
    _rank_muts_per_pos,
    _render_structure,
    _set_color_legend,
)

CLOUD_NO_MUT_RADIUS = 1.0
CLOUD_MUT_RADIUS = (1.2, 2.8)  # Mutated CA sphere radius range scaled by `MUT_TIERS`

CLOUD_NO_MUT_TRANSPARENCY = 30
PIXEL_SIZE = 0.02  # Angstroms per pixel


def cloud(
    structure: Structure,
    domains: list[Domain] | None = None,
    domain_palette: str = "hls",
    mut_counts: dict[int, int] | None = None,
    smr_pos: set[int] | None = None,
    rotate_ligand: bool = True,
    show_legend: bool = True,
    legend_kws: dict[str, Any] | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Visualize protein structure as one CA sphere per residue, colored by domain.

    Mutated residues are drawn solid, with sphere radius representing mutation tier.
    Non-mutated residues are drawn with transparency.

    Args:
        structure: Structure from a loader, e.g. `AlphaFoldLoader()("P42336")`.
            Its `chain` holds the protein.
        domains: `(accession, name, start, end)` domains to color by, with inclusive
            bounds. Colored like the "envelope" surface of `prot3d`.
            None leaves every residue gray.
        domain_palette: Color palette for domain classification accepted by `seaborn.color_palette`.
        mut_counts: Residue position as keys, mutation count as values.
        smr_pos: Residue positions of the SMR to turn toward the viewer.
        rotate_ligand: If True, include ligand centroids in the sum vector for rotation.
        show_legend: If True, add a legend of the domains and the mutation sphere sizes.
        legend_kws: Keyword arguments passed to `matplotlib.offsetbox.AnchoredOffsetbox`.
        ax: Existing Axes; if None, creates a 5x5 figure.

    Returns:
        Axes: The Axes with the rendered structure drawn.
    """
    chain = structure.chain
    residues = _parse_residues(structure.atoms, chain)
    if not residues:
        raise ValueError(f"No amino acid found in chain {chain!r}.")
    domains = domains or []
    maf = pl.DataFrame(
        {"aa_pos": [pos for pos, n in (mut_counts or {}).items() for _ in range(n)]},
        schema={"aa_pos": pl.Int64},
    )
    mut_ranks = _rank_muts_per_pos(maf, mut_tiers=MUT_TIERS)
    domain_colors = _domain_colors({acc for acc, *_ in domains}, domain_palette)

    cmds = _build_cloud_cmds(
        chain=chain,
        residues=residues,
        domain_cmds=[
            f"color #1/{chain}:{start}-{end}@CA {domain_colors[acc]}"
            for acc, _name, start, end in domains
        ],
        mut_ranks=mut_ranks,
    )
    ax = _render_structure(
        structure, cmds, smr_pos or set(), rotate_ligand, ax=ax, pixel_size=PIXEL_SIZE
    )

    # Scale legend marker to match ChimeraX pixel size
    img_h, img_w = ax.images[-1].get_size()
    box = ax.get_window_extent()
    pt_per_px = min(box.width / img_w, box.height / img_h) * 72 / ax.figure.dpi
    pt_per_angstrom = pt_per_px / PIXEL_SIZE

    legend_groups: dict[str, list[tuple[str, str] | tuple[str, str, float]]] = {}
    if domains:
        names = {acc: name for acc, name, *_ in domains}
        legend_groups["Domain"] = [(domain_colors[acc], name) for acc, name in names.items()]
    if residues & mut_ranks.keys():
        legend_groups["Mutations"] = [
            (COLOR_REST, label, radius * pt_per_angstrom)
            for label, radius in [
                ("No mutation", CLOUD_NO_MUT_RADIUS),
                ("Low count", _compute_mut_radius(1)),
                ("Medium count", _compute_mut_radius((MUT_TIERS + 1) // 2)),
                ("High count", _compute_mut_radius(MUT_TIERS)),
            ]
        ]
    if show_legend and legend_groups:
        _set_color_legend(ax, legend_groups, **(legend_kws or {}))

    return ax


def _parse_residues(atoms: pl.DataFrame, chain: str) -> set[int]:
    """Parse amino acid residue positions of `chain` from CA atoms."""
    return set(
        atoms.filter(
            (pl.col("record") == "ATOM")
            & (pl.col("atom_name") == "CA")
            & pl.col("res_name").is_in(list(AMINO_ACIDS))
            & (pl.col("chain") == chain)
        )["res_num"]
    )


def _build_cloud_cmds(
    chain: str,
    residues: set[int],
    domain_cmds: list[str],
    mut_ranks: dict[int, int],
) -> list[str]:
    """Build ChimeraX render command list for `chain`."""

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
    cmds.extend(domain_cmds)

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
