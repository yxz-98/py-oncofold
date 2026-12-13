"""Visualize highlighted regions and mutation distribution in 3D structure."""

import copy
import re
import warnings
from collections.abc import Iterable
from typing import Any, Literal, get_args

import polars as pl
import seaborn as sns
from Bio.Data.PDBData import protein_letters_3to1_extended
from matplotlib.axes import Axes
from matplotlib.colors import to_hex

from ..adapters import AlphaFoldLoader, fetch_interpro, fetch_protein_sequence
from ..adapters.interpro import Domain
from ..core import Mutation, Reference
from ..core.annotation import annotate
from ..services.loaders import StructureLoader
from .cloud import _cloud
from .helpers import (
    COLOR_REST,
    MUT_TIERS,
    _domain_colors,
    _pack_domain_into_rows,
    _parse_residues,
    _rank_muts_per_pos,
    _render_structure,
    _resolve_gene_entries,
    _select_ligands,
    _set_color_legend,
)

COLOR_CARTOON_SMR_NO_MUT = "#e2ccf2"  # Light violet
COLOR_LIGAND = "red"
MUT_PALETTE = ("Blues", "Purples")  # Out-of-SMR, In-SMR
ENVELOPE_TRANSPARENCY = 90  # "envelope" mode protein domain color transparency
MIN_RESIDUE_MATCHING = 1  # Ratio of chain residues matching UniProt at positions
RESIDUE_RANGE = re.compile(r"(?:([^:]+):)?(\d+)(?:-(\d+))?")  # "[chain:]start[-end]"
LABEL_FONTSIZE = 8
LABEL_HEIGHT = 2.0  # Label height with its frame, in font sizes
LABEL_MARGIN = 0.02  # Gap between the image and a label column, as fraction


Mode = Literal["cartoon", "envelope", "cloud"]


def prot3d(
    mutation: Mutation,
    reference: Reference,
    gene: str,
    loader: StructureLoader | None = None,
    mode: Mode = "envelope",
    domains: bool | list[Domain] = True,
    domain_palette: str = "hls",
    simplify_domains: bool = True,
    ligands: bool | list[str] = True,
    chain_colors: dict[str, str] | None = None,
    residue_colors: dict[str, tuple[Iterable[int | str], str]] | None = None,
    labels: dict[int, str] | None = None,
    show_legend: bool = True,
    legend_kws: dict[str, Any] | None = None,
    extra_cmds: list[str] | None = None,
    post_view_cmds: list[str] | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Visualize protein structure with highlighted regions and mutations.

    Highlighted regions are turned to face the viewer, along with the ligands chosen by `ligands`.

    Three rendering modes, selected by `mode`:

    - "envelope" (default): protein as a translucent surface
      with the cartoon of highlighted regions inside. Surface is colored by InterPro domain.
      The cartoon is colored by mutation tiers. Falls back to "cartoon" if no highlighted region.
    - "cartoon": whole protein as a cartoon ribbon,
      colored by highlighted region and mutation.
    - "cloud": protein as one CA sphere per residue, colored by
      InterPro domain. Mutated residues are drawn solid, with sphere radius representing
      mutation tier. Non-mutated residues are drawn with transparency.

    The protein's chain is determined by `loader.chain`; see `loader` below.

    Cartoon colors for "envelope" and "cartoon" modes, inside or outside highlighted regions:

        | Gray:                                        no mutation, outside
        | Blue, light to dark:                         mutation tier low to high, outside
        | Light violet ("cartoon"), gray ("envelope"): no mutation, inside
        | Purple, light to dark:                       mutation tier low to high, inside

    Mutation counts at each position are binned over the whole gene into `MUT_TIERS` tiers.

    Args:
        mutation: `Mutation` object to plot.
        reference: `Reference` object for annotation, highlighted regions and structures.
            Structures not in `reference.structs` are fetched by `loader` (AlphaFold by default).
        gene: Hugo symbol or UniProt accession to plot.
            Must be in `reference`; missing accession and length are fetched
            from HGNC and UniProt.
        loader: Loader for the structure in `reference.structs`.
            `AlphaFoldLoader()` when `None` or not provided.
            Set the chain on loader to override the default chain "A".
            `AlphaFoldLoader` and `PDBeLoader` determine the chain automatically.
        mode: Rendering mode: "envelope" (default), "cartoon", or "cloud".
        domains: Whether and how to color the protein surface, or the
            "cloud" points, by domain. Used only in "envelope" and "cloud" modes.

            | `True`: fetch the domains from InterPro.
            | `False`: leave the surface gray.
            | List of `(accession, name, start, end)` as `tuple[str, str, int, int]`:
              color by provided domains.

            Overlapping domains are packed into rows greedily, and only the first row
            is colored; see `_pack_domain_into_rows`.
        domain_palette: Color palette for domain classification accepted by `seaborn.color_palette`.
            Used by "envelope" and "cloud" modes only.
        simplify_domains: If True, label domains with their InterPro short name;
            otherwise, with the full name.
        ligands: Ligands to draw in red and turn the view toward.
            Ligands are HETATM residues other than water, single-atom ions and modified amino acids.
            Providing a list can override the default choice.
            "cloud" mode does not draw ligands but turns the view toward them.

            | `True`: ligands on the protein's chain with more than one atom.
            | `False`: no ligands.
            | List: ligands named if on protein chain (list["ligand_name"]), or given by
              chain and residue number (list["chain:residue_number"]). Overriding
              default exclusions.

        chain_colors: Color additional chains with ChimeraX colors: `{chain: color}`.
            Drawn as a flat-colored ribbon alongside the protein's chain.
            None hides all other chains. Ignored in "cloud" mode.
        residue_colors: Residue colors to override with legend labels: `{label: (residues, color)}`.
            Overrides the plot's own colors without affecting the representation.
            Residues on chains not drawn are skipped.
            A label also adds a legend entry if it is not empty.
            Colors must be accepted by both ChimeraX and matplotlib, e.g. hex color codes.
            Residues are given as UniProt positions:

            | Position, as int or string: `{"label1": ([123, "456"], "#000000")}`
            | Range: `{"label2": (["123-456", "789-1011"], "#000000")}`
            | Either with a chain: `{"label3": (["A:123", "B:456-460"], "#000000")}`

        labels: Labels by residue position: `{position: label}`.
        show_legend: If True, add a color legend.
        legend_kws: Keyword arguments passed to `matplotlib.offsetbox.AnchoredOffsetbox`.
        extra_cmds: ChimeraX commands run after the plot's own, before the view is set.
        post_view_cmds: ChimeraX commands run after the view is set, e.g. to zoom in.
        ax: Existing Axes; if None, creates a 5x5 figure.

    Returns:
        Axes: The Axes with the rendered structure drawn.
    """
    if mode not in (valid_modes := get_args(Mode)):
        raise ValueError(f"Invalid mode {mode!r}; use one of {', '.join(map(repr, valid_modes))}.")
    gene_reference, gene, uniprot, length = _resolve_gene_entries(reference, gene)

    if loader is not None:
        loader = copy.copy(loader)
        loader.uniprot = uniprot

    structure = (loader or AlphaFoldLoader())(reference.structs.get(uniprot) or uniprot)
    chain = structure.chain

    pdb_chains = set(structure.atoms.filter(pl.col("record") == "ATOM")["chain"].unique())
    if chain not in pdb_chains:
        raise ValueError(f"Chain {chain!r} not in PDB. Available: {sorted(pdb_chains)}.")
    chain_colors = dict(chain_colors or {})
    if missing := sorted(set(chain_colors) - pdb_chains):
        chain_colors = {c: color for c, color in chain_colors.items() if c in pdb_chains}
        warnings.warn(f"Skipping chains not in PDB: {missing}.", stacklevel=2)
    residues = _parse_residues(structure.atoms, chain)
    if length is not None and residues != set(range(1, length + 1)):
        warnings.warn(
            f"Chain {chain!r} residues do not match 1-{length} of {gene!r}; "
            "positions outside them are not drawn.",
            stacklevel=2,
        )
    sequence = fetch_protein_sequence(uniprot)
    if sequence is not None:
        matches, total = _numbering_match(structure.atoms, chain, sequence)
        if not total or matches / total < MIN_RESIDUE_MATCHING:
            warnings.warn(
                f"Chain {chain!r} differs from {uniprot!r} at {total - matches} of {total} "
                "residues; positions may be drawn at the wrong residues.",
                stacklevel=2,
            )

    maf = (
        annotate(mutation, reference)
        .filter(pl.col("Hugo_Symbol") == gene)
        .collect(engine="streaming")
    )
    smr_regions = (
        gene_reference.span()
        .filter(pl.col("uniprot") == uniprot)
        .select("start", "end")
        .collect(engine="streaming")
        .rows()
        if gene_reference.props is not None
        else []
    )

    # Calculate mutation ranks
    mut_ranks = _rank_muts_per_pos(maf, mut_tiers=MUT_TIERS)
    smr_pos = {p for start, end in smr_regions for p in range(start, end + 1)}
    if not smr_pos and not mut_ranks:
        raise ValueError(f"{gene!r} has no SMR and no mutations to show.")

    # Fall back to cartoon if no SMR
    if mode == "envelope" and not (smr_pos & residues):
        warnings.warn(f"No SMR of {gene!r} in chain {chain!r}; drawing cartoon.", stacklevel=2)
        mode = "cartoon"

    # Build domains and domain colors
    domain_list: list[Domain] = []
    if mode in ("envelope", "cloud") and domains:
        domain_list = (
            domains
            if isinstance(domains, list)
            else fetch_interpro(uniprot, simplify_domains) or []
        )
        domain_rows = _pack_domain_into_rows(domain_list, domain_stacking_n=1)
        domain_list = domain_rows[0][1] if domain_rows else []
    domain_colors = _domain_colors({acc for acc, *_ in domain_list}, domain_palette)

    # Select ligands
    ligand_atoms = _select_ligands(structure.atoms, chain, ligands)

    # Resolve `residue_colors` for drawn residues
    drawn = {chain: residues & smr_pos if mode == "envelope" else residues}
    if mode != "cloud":
        drawn.update({c: _parse_residues(structure.atoms, c) for c in chain_colors})
    drawn_residue_colors = _residue_colors(residue_colors or {}, chain, drawn)

    # Resolve labels
    labels = labels or {}
    label_residues = set(labels) & residues
    if missing := sorted(set(labels) - residues):
        warnings.warn(f"Skipping labels of residues not drawn: {chain!r}: {missing}.", stacklevel=2)

    if mode == "cloud":
        ax, probes = _cloud(
            structure,
            residues=residues,
            mut_ranks=mut_ranks,
            domains=domain_list,
            domain_colors=domain_colors,
            ligand_atoms=ligand_atoms,
            residue_colors=drawn_residue_colors,
            smr_pos=smr_pos,
            label_residues=label_residues,
            show_legend=show_legend,
            legend_kws=legend_kws,
            extra_cmds=extra_cmds or [],
            post_view_cmds=post_view_cmds or [],
            ax=ax,
        )
        _draw_labels(ax, probes, labels)
        return ax

    # Build domain commands
    domain_cmds = [
        f"color #1/{chain}:{start}-{end} {to_hex(sns.saturate(domain_colors[acc]))} target s"
        for acc, _name, start, end in domain_list
    ]

    # Build additional residue color commands
    residue_cmds = [
        f"color #{1 if chain == structure.chain else 2}/{chain}:"
        f"{','.join(map(str, sorted(pos)))} {color} target c"
        for residues_by_chain, color in drawn_residue_colors.values()
        for chain, pos in residues_by_chain.items()
    ]

    # Build commands and render structure
    if mode == "envelope":
        cmds = _envelope_cmds(
            chain, smr_regions, smr_pos, mut_ranks, domain_cmds, ligand_atoms, chain_colors
        )
    else:
        cmds = _cartoon_cmds(chain, smr_regions, smr_pos, mut_ranks, ligand_atoms, chain_colors)
    cmds.extend(residue_cmds)  # Override residue colors
    ax, probes = _render_structure(
        structure,
        cmds,
        smr_pos,
        ligand_atoms,
        n_models=2 if chain_colors else 1,
        label_residues=label_residues,
        extra_cmds=extra_cmds or [],
        post_view_cmds=post_view_cmds or [],
        ax=ax,
    )

    # Build legend groups
    legend_groups: dict[str, tuple[str, str | None]] = {}
    drawn_muts = mut_ranks.keys() & residues
    in_palette = MUT_PALETTE[1] if (drawn_muts & smr_pos) else None
    out_palette = MUT_PALETTE[0] if (drawn_muts - smr_pos) else None
    match mode, bool(smr_pos & residues):
        case "envelope", _:
            legend_groups[""] = (COLOR_REST, in_palette)
        case "cartoon", True:
            legend_groups["In SMR"] = (COLOR_CARTOON_SMR_NO_MUT, in_palette)
            legend_groups["Outside SMR"] = (COLOR_REST, out_palette)
        case "cartoon", False:
            legend_groups["Mutations"] = (COLOR_REST, out_palette)
    if show_legend:
        _set_structure_legend(ax, drawn_residue_colors, legend_groups, **(legend_kws or {}))
    _draw_labels(ax, probes, labels)

    return ax


def _numbering_match(atoms: pl.DataFrame, chain: str, sequence: str) -> tuple[int, int]:
    """Count `chain` residues matching `sequence` at their positions, and residues compared."""
    residues = atoms.filter(
        (pl.col("atom_name") == "CA")
        & (pl.col("chain") == chain)
        & pl.col("res_num").is_between(1, len(sequence))
        & pl.col("res_name").is_in(list(protein_letters_3to1_extended))
    ).unique("res_num")
    matches = sum(
        sequence[num - 1] == protein_letters_3to1_extended[name]
        for num, name in residues.select("res_num", "res_name").iter_rows()
    )

    return matches, residues.height


def _envelope_cmds(
    chain: str,
    smr_regions: list[tuple[int, int]],
    smr_pos: set[int],
    mut_ranks: dict[int, int],
    domain_cmds: list[str] | None,
    ligand_atoms: pl.DataFrame,
    chain_colors: dict[str, str],
) -> list[str]:
    """Build ChimeraX commands of "envelope" mode in paint order: a later command wins.

    `chain` plotted in model `#1`; other chains plotted in model `#2`.
    """
    return [
        *_show_cartoon_cmds(chain, f"#1/{chain}:{_smr_ranges_to_str(smr_regions)}"),
        *_mutation_color_cmds(chain, smr_pos, mut_ranks),
        "lighting default",
        *_surface_cmds(chain, domain_cmds),
        *_partner_chain_cmds(chain_colors),
        *_ligand_cmds(ligand_atoms),
    ]


def _cartoon_cmds(
    chain: str,
    smr_regions: list[tuple[int, int]],
    smr_pos: set[int],
    mut_ranks: dict[int, int],
    ligand_atoms: pl.DataFrame,
    chain_colors: dict[str, str],
) -> list[str]:
    """Build ChimeraX commands of "cartoon" mode in paint order: a later command wins.

    `chain` plotted in model `#1`; other chains plotted in model `#2`.
    """
    smr_spec = f"#1/{chain}:{_smr_ranges_to_str(smr_regions)}" if smr_regions else None

    return [
        *_show_cartoon_cmds(chain, f"#1/{chain}"),
        *_smr_color_cmds(smr_spec),
        *_mutation_color_cmds(chain, smr_pos, mut_ranks),
        "lighting default",
        *_partner_chain_cmds(chain_colors),
        *_ligand_cmds(ligand_atoms),
    ]


def _show_cartoon_cmds(chain: str, spec: str) -> list[str]:
    """Show `spec` as cartoon, with the cartoon of `chain` gray."""
    cmds = []
    # Set up cartoon style for model #1
    cmds.append(f"show {spec} cartoon")
    cmds.append("cartoon style #1 width 3 thickness 1.5")

    # Color cartoon gray
    cmds.append(f"color #1/{chain} {COLOR_REST} target c")
    return cmds


def _smr_color_cmds(smr_spec: str | None) -> list[str]:
    """Color the SMR cartoon light violet, under the mutation colors."""
    cmds = []
    # Color non-mutated SMR
    if smr_spec:
        cmds.append(f"color {smr_spec} {COLOR_CARTOON_SMR_NO_MUT} target c")
    return cmds


def _mutation_color_cmds(chain: str, smr_pos: set[int], mut_ranks: dict[int, int]) -> list[str]:
    """Color the cartoon of mutated residues by tier, in purple inside SMR and blue outside."""
    cmds = []
    # Color mutated residues
    tier_groups: dict[tuple[bool, int], list[int]] = {}
    for pos, tier in sorted((mut_ranks or {}).items()):
        in_smr = pos in (smr_pos or set())
        tier_groups.setdefault((in_smr, tier), []).append(pos)
    for (in_smr, tier), positions in tier_groups.items():
        color = _mut_colors(MUT_PALETTE[in_smr])[tier - 1]  # False: outside SMR, True: inside SMR
        cmds.append(f"color #1/{chain}:{','.join(map(str, positions))} {color} target c")
    return cmds


def _surface_cmds(chain: str, domain_cmds: list[str] | None) -> list[str]:
    """Draw `chain` as a gray translucent surface, colored by `domain_cmds`."""
    cmds = []
    # Add translucent surface colored by domain
    cmds.extend([f"surface #1/{chain}", f"color #1/{chain} {COLOR_REST} target s"])
    cmds.extend(domain_cmds or [])
    cmds.append(f"transparency #1/{chain} {ENVELOPE_TRANSPARENCY} target s")
    return cmds


def _partner_chain_cmds(chain_colors: dict[str, str]) -> list[str]:
    """Draw the `chain_colors` chains from model `#2` as flat-colored tubes."""
    cmds = []
    # Draw other chains from model #2
    if chain_colors:
        cmds.append("cartoon style #2 modeHelix tube radius 0.8 width 0.3 thickness 0.3")
        for other_c, color in chain_colors.items():
            cmds.extend([f"show #2/{other_c} cartoon", f"color #2/{other_c} {color}"])
    return cmds


def _ligand_cmds(ligand_atoms: pl.DataFrame | None) -> list[str]:
    """Show the ligands of `ligand_atoms` as red sticks."""
    cmds = []
    # Show and color the ligands from `_select_ligands`
    if ligand_atoms is not None and not ligand_atoms.is_empty():
        spec = " | ".join(
            f"#1/{c}:{r}"
            for c, r in (
                ligand_atoms.unique(["chain", "res_num"], maintain_order=True)
                .select("chain", "res_num")
                .iter_rows()
            )
        )
        cmds.extend([f"show {spec} atoms", f"style {spec} stick", f"color {spec} {COLOR_LIGAND}"])

    return cmds


def _residue_colors(
    residue_colors: dict[str, tuple[Iterable[int | str], str]],
    chain: str,
    drawn: dict[str, set[int]],  # Residues by chain
) -> dict[str, tuple[dict[str, set[int]], str]]:
    """Resolve `residue_colors` to `{label: ({chain: drawn}, color)}`.

    Residues without a chain are on `chain`.
    """
    resolved = {}
    skipped = set()
    for label, (residues, color) in residue_colors.items():
        hits: dict[str, set[int]] = {}
        for res_pos in residues:
            match = RESIDUE_RANGE.fullmatch(str(res_pos).replace(" ", ""))
            if match is None:
                raise ValueError(f"Invalid residue {res_pos!r}.")
            res_chain, start, end = match.groups()
            res_chain = res_chain or chain
            if res_chain not in drawn:
                skipped.add(res_chain)
                continue
            nums = set(range(int(start), int(end or start) + 1)) & drawn[res_chain]
            hits.setdefault(res_chain, set()).update(nums)
        if hits := {c: nums for c, nums in hits.items() if nums}:
            resolved[label] = (hits, color)

    if skipped:
        warnings.warn(
            f"Skipping residue colors on chains not drawn: {sorted(skipped)}.", stacklevel=3
        )

    return resolved


def _smr_ranges_to_str(smr_regions: list[tuple[int, int]]) -> str:
    """Create SMR regions string in ChimeraX range syntax, e.g. '1-5,10-10,12-14'.

    Note: ChimeraX ranges are inclusive on both ends.
    """
    regions: list[str] = []
    for start, end in smr_regions:
        regions.append(f"{start}-{end}")
    return ",".join(regions)


def _mut_colors(palette: str) -> list[str]:
    """Hex colors of `MUT_TIERS` mutation tiers, without the ten lightest shades."""
    return sns.color_palette(palette, MUT_TIERS + 10).as_hex()[10:]


def _draw_labels(ax: Axes, probes: dict[int, tuple[float, float]], labels: dict[int, str]) -> None:
    """Draw label tags for residues.

    The label text will be positioned on the same side as the probe.
    """
    # Label spacing
    height, width = ax.images[-1].get_size()
    ax.apply_aspect()
    (_, y0), (_, y1) = ax.transData.transform([(0, 0), (0, 1)])
    gap = LABEL_HEIGHT * LABEL_FONTSIZE * ax.figure.dpi / 72 / abs(y1 - y0)

    # Avoid legends
    legends = [
        ax.transData.inverted().transform(artist.get_window_extent().get_points())
        for artist in (*ax.artists, ax.get_legend())
        if artist is not None
    ]

    for on_left in (True, False):
        # Stack labels per side
        x = -LABEL_MARGIN * width if on_left else (1 + LABEL_MARGIN) * width
        blocked = sorted(
            (box[:, 1].min() - gap / 2, box[:, 1].max() + gap / 2)
            for box in legends
            if (box[:, 0].min() < x if on_left else box[:, 0].max() > x)
        )
        side = sorted(
            (probes[res][1], res)
            for res in labels
            if res in probes and (probes[res][0] < width / 2) == on_left
        )
        ys = [y for y, _ in side]
        for i in range(len(ys)):
            if i:
                ys[i] = max(ys[i], ys[i - 1] + gap)
            for top, bottom in blocked:
                if top < ys[i] < bottom:
                    ys[i] = bottom
        for i in reversed(range(len(ys))):
            ys[i] = min(ys[i], ys[i + 1] - gap if i + 1 < len(ys) else height - gap / 2)

        # Draw labels
        for (_, res), y in zip(side, ys, strict=True):
            ax.annotate(
                labels[res],
                xy=probes[res],
                xytext=(x, y),
                fontsize=LABEL_FONTSIZE,
                ha="right" if on_left else "left",
                va="center",
                bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "black", "lw": 0.9},
                arrowprops={
                    "arrowstyle": "-",
                    "linestyle": (0, (4, 3)),
                    "lw": 0.9,
                    "shrinkA": 0,
                    "shrinkB": 0,
                },
            )


def _set_structure_legend(
    ax: Axes,
    residue_colors: dict[str, tuple[dict[str, set[int]], str]],
    groups: dict[str, tuple[str, str | None]],  # legend group title, (no_mut_color, mut_palette)
    **kwargs: Any,  # Pass to `_set_color_legend`
) -> None:
    """Add the color legend for the residue `groups` by inside or outside SMR."""
    legend_groups: dict[str, list[tuple[str, str]]] = {}
    if any(residue_colors):
        legend_groups[""] = [
            (color, label) for label, (_, color) in residue_colors.items() if label
        ]
    for title, (no_mut_color, palette) in groups.items():
        entries = [(no_mut_color, "No mutation")]
        if palette is not None:
            mut_colors = _mut_colors(palette)
            entries.extend(
                [
                    (mut_colors[0], "Low count"),
                    (mut_colors[(MUT_TIERS - 1) // 2], "Medium count"),
                    (mut_colors[MUT_TIERS - 1], "High count"),
                ]
            )
        legend_groups.setdefault(title, []).extend(entries)

    _set_color_legend(ax, legend_groups, **kwargs)
