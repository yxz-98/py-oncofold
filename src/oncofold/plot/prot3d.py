"""Visualize SMR and mutation distribution in 3D structure."""

import copy
import warnings
from typing import Any, Literal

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
from .cloud import cloud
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


Mode = Literal["cartoon", "envelope", "cloud"]


def prot3d(
    mutation: Mutation,
    reference: Reference,
    gene: str,
    mode: Mode = "envelope",
    color_domains: bool | list[Domain] = True,
    domain_palette: str = "hls",
    simplify_domains: bool = True,
    ligands: bool | list[str] = True,
    chain_colors: dict[str, str] | None = None,
    extra_cmds: list[str] | None = None,
    show_legend: bool = True,
    legend_kws: dict[str, Any] | None = None,
    loader: StructureLoader | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Visualize protein structure with SMR highlighting and mutations.

    SMRs are turned to face the viewer, along with the ligands chosen by `ligands`.

    Three rendering modes, selected by `mode`:

    - "envelope" (default): protein as a translucent surface
      with SMR cartoon inside. Surface is colored by InterPro domain.
      SMR cartoon is colored by mutation tiers. Falls back to "cartoon" if no SMR.
    - "cartoon": whole protein as a cartoon ribbon,
      colored by SMR and mutation.
    - "cloud": protein as one CA sphere per residue, colored by
      InterPro domain. Mutated residues are drawn solid, with sphere radius representing
      mutation tier. Non-mutated residues are drawn with transparency.
      See `cloud`. This mode can be plotted directly with `cloud`.

    The protein's chain is determined by `loader.chain`; see `loader` below.

    Cartoon colors for "envelope" and "cartoon" modes:

        | Gray:                                        no mutation, outside SMR
        | Blue, light to dark:                         mutation tier low to high, outside SMR
        | Light violet ("cartoon"), gray ("envelope"): no mutation, inside SMR
        | Purple, light to dark:                       mutation tier low to high, inside SMR

    Mutation counts at each position are binned over the whole gene into `MUT_TIERS` tiers.

    Args:
        mutation: `Mutation` object to plot.
        reference: `Reference` object for annotation, SMR data and structures.
            Structures not in `reference.structs` are fetched by `loader` (AlphaFold by default).
        gene: Hugo symbol or UniProt accession to plot.
            Must be in `reference`; missing accession and length are fetched
            from HGNC and UniProt.
        mode: Rendering mode: "envelope" (default), "cartoon", or "cloud".
        color_domains: Whether and how to color the protein surface, or the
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
        extra_cmds: ChimeraX commands run after the plot's own, before the view is set.
            The protein's chain is in model `#1`; chains in `chain_colors` are in model `#2`.
            Ignored in "cloud" mode.
        show_legend: If True, add a color legend.
        legend_kws: Keyword arguments passed to `matplotlib.offsetbox.AnchoredOffsetbox`.
        loader: Loader for the structure in `reference.structs`.
            `AlphaFoldLoader()` when `None` or not provided.
            Set the chain on loader to override the default chain "A".
            `AlphaFoldLoader` and `PDBeLoader` determine the chain automatically.
        ax: Existing Axes; if None, creates a 5x5 figure.

    Returns:
        Axes: The Axes with the rendered structure drawn.
    """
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
    mut_ranks = _rank_muts_per_pos(maf, mut_tiers=MUT_TIERS)
    smr_pos = {p for start, end in smr_regions for p in range(start, end + 1)}
    if not smr_pos and not mut_ranks:
        raise ValueError(f"{gene!r} has no SMR and no mutations to show.")

    # Fall back to cartoon if no SMR
    if mode == "envelope" and not (smr_pos & residues):
        warnings.warn(f"No SMR of {gene!r} in chain {chain!r}; drawing cartoon.", stacklevel=2)
        mode = "cartoon"

    domains = []
    if mode in ("envelope", "cloud") and color_domains:
        domains = (
            color_domains
            if isinstance(color_domains, list)
            else fetch_interpro(uniprot, simplify_domains) or []
        )
        domains = _pack_domain_into_rows(domains, domain_stacking_n=1)
        domains = domains[0][1] if domains else []

    if mode == "cloud":
        return cloud(
            structure,
            domains=domains,
            domain_palette=domain_palette,
            mut_counts=dict(maf.drop_nulls("aa_pos").group_by("aa_pos").len().iter_rows()),
            smr_pos=smr_pos,
            ligands=ligands,
            show_legend=show_legend,
            legend_kws=legend_kws,
            ax=ax,
        )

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
        case _:
            raise ValueError(f"Invalid mode {mode!r}; use 'envelope', 'cartoon' or 'cloud'.")

    domain_cmds = None
    if domains:
        domain_colors = _domain_colors({acc for acc, *_ in domains}, domain_palette)
        domain_cmds = [
            f"color #1/{chain}:{start}-{end} {to_hex(sns.saturate(domain_colors[acc]))} target s"
            for acc, _name, start, end in domains
        ]

    ligand_atoms = _select_ligands(structure.atoms, chain, ligands)
    cmds = _build_render_cmds(
        mode,
        chain=chain,
        chain_colors=chain_colors,
        ligand_atoms=ligand_atoms,
        smr_regions=smr_regions if smr_regions else None,
        smr_pos=smr_pos,
        mut_ranks=mut_ranks,
        domain_cmds=domain_cmds,
    )
    cmds.extend(extra_cmds or [])
    ax = _render_structure(
        structure, cmds, smr_pos, ligand_atoms, ax=ax, n_models=2 if chain_colors else 1
    )

    if show_legend:
        _set_structure_legend(ax, legend_groups, **(legend_kws or {}))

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


def _build_render_cmds(
    mode: Mode,
    chain: str = "A",
    chain_colors: dict[str, str] | None = None,
    ligand_atoms: pl.DataFrame | None = None,
    smr_regions: list[tuple[int, int]] | None = None,
    smr_pos: set[int] | None = None,
    mut_ranks: dict[int, int] | None = None,
    domain_cmds: list[str] | None = None,
) -> list[str]:
    """Build ChimeraX render command list for the given `mode` and `chain`.

    `chain` plotted in model `#1`; other chains plotted in model `#2`.
    """
    smr_spec = f"#1/{chain}:{_smr_ranges_to_str(smr_regions)}" if smr_regions else None

    cmds = []
    # Set up cartoon style for model #1
    if mode == "envelope":  # Only SMR cartoon
        if smr_spec:
            cmds.append(f"show {smr_spec} cartoon")
    else:  # "cartoon": whole protein as ribbon
        cmds.append(f"show #1/{chain} cartoon")
    cmds.append("cartoon style #1 width 3 thickness 1.5")

    # Color cartoon gray
    cmds.append(f"color #1/{chain} {COLOR_REST} target c")
    # Color non-mutated SMR
    if mode == "cartoon" and smr_spec:
        cmds.append(f"color {smr_spec} {COLOR_CARTOON_SMR_NO_MUT} target c")
    # Color mutated residues
    tier_groups: dict[tuple[bool, int], list[int]] = {}
    for pos, tier in sorted((mut_ranks or {}).items()):
        in_smr = pos in (smr_pos or set())
        tier_groups.setdefault((in_smr, tier), []).append(pos)
    for (in_smr, tier), positions in tier_groups.items():
        color = _mut_colors(MUT_PALETTE[in_smr])[tier - 1]  # False: outside SMR, True: inside SMR
        cmds.append(f"color #1/{chain}:{','.join(map(str, positions))} {color} target c")
    cmds.append("lighting default")

    # Add translucent surface colored by domain
    if mode == "envelope":
        cmds.extend([f"surface #1/{chain}", f"color #1/{chain} {COLOR_REST} target s"])
        cmds.extend(domain_cmds or [])
        cmds.append(f"transparency #1/{chain} {ENVELOPE_TRANSPARENCY} target s")

    # Draw other chains from model #2
    if chain_colors:
        cmds.append("cartoon style #2 modeHelix tube radius 0.8 width 0.3 thickness 0.3")
        for other_c, color in chain_colors.items():
            cmds.extend([f"show #2/{other_c} cartoon", f"color #2/{other_c} {color}"])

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


def _set_structure_legend(
    ax: Axes,
    groups: dict[str, tuple[str, str | None]],  # legend group title, (no_mut_color, mut_palette)
    **kwargs: Any,  # Pass to `_set_color_legend`
) -> None:
    """Add the color legend for the residue `groups` by inside or outside SMR."""
    legend_groups: dict[str, list[tuple[str, str]]] = {}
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
        legend_groups[title] = entries

    _set_color_legend(ax, legend_groups, **kwargs)
