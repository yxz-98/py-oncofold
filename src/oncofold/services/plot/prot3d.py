"""Visualize SMR and mutation distribution in 3D structure."""

import tempfile
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import polars as pl
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.colors import to_hex
from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, HPacker, TextArea, VPacker
from matplotlib.patches import Rectangle

from ...adapters import PDBLoader, fetch_interpro, render_chimerax
from ...adapters.interpro import Domain
from ...adapters.pdb import PDB_CHAIN
from ...core import Mutation, Reference
from ...core.annotation import annotate
from ..build import resolve_entries
from ..loaders import StructureLoader
from .helpers import (
    COLOR_REST,
    _build_rotate_cmd,
    _crop_chimerax_padding,
    _domain_colors,
    _pack_domain_into_rows,
    _rank_muts_per_pos,
)

if TYPE_CHECKING:
    from matplotlib.artist import Artist


COLOR_CARTOON_SMR_NO_MUT = "#e2ccf2"  # Light violet
COLOR_LIGAND = "red"
MUT_PALETTE = ("Blues", "Purples")  # Out-of-SMR, In-SMR
MUT_TIERS = 10  # Max mutation count tiers to show
ENVELOPE_TRANSPARENCY = 90  # "envelope" mode protein domain color transparency


Mode = Literal["cartoon", "envelope"]


def prot3d(
    mutation: Mutation,
    reference: Reference,
    gene: str,
    mode: Mode = "envelope",
    color_domains: bool | list[Domain] = True,
    domain_palette: str = "hls",
    show_ligand: bool = True,
    chain: str = "A",
    other_chains: dict[str, str] | None = None,
    loader: StructureLoader | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Visualize protein structure with SMR highlighting and mutations.

    Two rendering modes, selected by `mode`:

    - "envelope" (default): protein (specified by `chain`) as a translucent surface
      with SMR cartoon inside. Surface is colored by InterPro domain.
      SMR cartoon is colored by mutation tiers. Falls back to "cartoon" if no SMR.
    - "cartoon": whole protein (specified by `chain`) as a cartoon ribbon,
      colored by SMR and mutation.

    Cartoon colors, the same in both modes:

        | Gray:                                        no mutation, outside SMR
        | Blue, light to dark:                         mutation tier low to high, outside SMR
        | Light violet ("cartoon"), gray ("envelope"): no mutation, inside SMR
        | Purple, light to dark:                       mutation tier low to high, inside SMR

    Mutation counts at each position are binned over the whole gene into `MUT_TIERS` tiers.

    Args:
        mutation: `Mutation` object to plot.
        reference: `Reference` object for annotation, SMR data and structures.
            Structures not in `reference.structs` are fetched by `loader` (AlphaFold by default).
        gene: HUGO symbol or UniProt accession to plot.
            Must be in `reference`; missing accession and length are fetched
            from HGNC and UniProt.
        mode: Rendering mode: "envelope" (default) or "cartoon".
        color_domains: Whether and how to color the protein surface by domain.
            Used only in "envelope" mode.

            | `True`: fetch the domains from InterPro.
            | `False`: leave the surface gray.
            | List of `(accession, name, start, end)` as `tuple[str, str, int, int]`:
              color by provided domains.

            Overlapping domains are packed into rows greedily, and only the first row
            is colored; see `_pack_domain_into_rows`.
        domain_palette: Color palette for domain classification accepted by `seaborn.color_palette`.
            Used only in "envelope" mode.
        show_ligand: If True, show non-protein ligands and nucleic acids in red,
            and turn the view toward them and the SMR.
        chain: Chain that holds the gene's protein. Default is "A".
        other_chains: Color additional chains with ChimeraX colors: `{chain: color}`.
            Drawn as a flat-colored ribbon alongside `chain`.
            None hides all other chains but `chain`.
        loader: Loader for the structure in `reference.structs`, or for the accession
            when `structs` has none. None uses `PDBLoader(source="alphafold")`.
        ax: Existing Axes; if None, creates a 5x5 figure.

    Returns:
        Axes: The Axes with the rendered structure drawn.
    """
    gene_reference = resolve_entries(reference.subset(gene))
    entries_df = (
        gene_reference.entries.collect(engine="streaming")
        .drop_nulls(["gene", "uniprot"])
        .select("gene", "uniprot")
    )
    if entries_df.is_empty():
        raise ValueError(f"{gene!r} not found in `reference.entries`.")
    gene, uniprot = entries_df.row(0)

    pdb_text = (loader or PDBLoader(source="alphafold"))(reference.structs.get(uniprot) or uniprot)

    pdb_chains = {
        line[PDB_CHAIN]
        for line in pdb_text.splitlines()
        if line.startswith("ATOM") and len(line) >= PDB_CHAIN.stop
    }
    if chain not in pdb_chains:
        raise ValueError(f"Chain {chain!r} not in PDB. Available: {sorted(pdb_chains)}.")
    other_chains = dict(other_chains or {})
    if missing := sorted(set(other_chains) - pdb_chains):
        other_chains = {c: color for c, color in other_chains.items() if c in pdb_chains}
        warnings.warn(f"Skipping chains not in PDB: {missing}.", stacklevel=2)

    maf = annotate(mutation.subset(gene), gene_reference).collect(engine="streaming")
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
    if mode == "envelope" and not smr_pos:
        warnings.warn(f"No SMR for {gene!r}; drawing cartoon.", stacklevel=2)
        mode = "cartoon"

    legend_groups: dict[str, tuple[str, str | None]] = {}
    in_palette = MUT_PALETTE[1] if (mut_ranks.keys() & smr_pos) else None
    out_palette = MUT_PALETTE[0] if (mut_ranks.keys() - smr_pos) else None
    match mode, bool(smr_pos):
        case "envelope", _:
            legend_groups[""] = (COLOR_REST, in_palette)
        case "cartoon", True:
            legend_groups["In SMR"] = (COLOR_CARTOON_SMR_NO_MUT, in_palette)
            legend_groups["Outside SMR"] = (COLOR_REST, out_palette)
        case "cartoon", False:
            legend_groups["Mutations"] = (COLOR_REST, out_palette)

    domains, domain_colors, domain_cmds = [], None, None
    if mode == "envelope" and color_domains:
        domains = color_domains if isinstance(color_domains, list) else fetch_interpro(uniprot)
        domains = _pack_domain_into_rows(domains, domain_stacking_n=1)
        domains = domains[0][1] if domains else []
        domain_colors = _domain_colors({acc for acc, *_ in domains}, domain_palette)
        domain_cmds = (
            [
                f"color #1/{chain}:{start}-{end} "
                f"{to_hex(sns.saturate(domain_colors[acc]))} target s"
                for acc, _name, start, end in domains
            ]
            if domains
            else None
        )

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_pdb = Path(tmp_dir) / f"oncofold_{uniprot}.pdb"
        tmp_pdb.write_text(pdb_text)
        cmds = _build_render_cmds(
            tmp_pdb,
            mode,
            chain=chain,
            other_chains=other_chains,
            show_ligand=show_ligand,
            smr_regions=smr_regions if smr_regions else None,
            smr_pos=smr_pos,
            mut_ranks=mut_ranks,
            domain_cmds=domain_cmds,
            orient_cmd=_build_rotate_cmd(pdb_text, smr_pos, chain, show_ligand),
        )
        tmp_png = Path(tmp_dir) / f"oncofold_{gene}.png"
        render_chimerax(cmds, out=tmp_png)
        img = _crop_chimerax_padding(mpimg.imread(tmp_png))

    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(img)
    ax.set_axis_off()

    _set_structure_legend(ax, legend_groups, loc="upper left", bbox_to_anchor=(1.0, 1.0))

    return ax


def _build_render_cmds(
    pdb_path: Path,
    mode: Mode,
    chain: str = "A",
    other_chains: dict[str, str] | None = None,
    show_ligand: bool = True,
    smr_regions: list[tuple[int, int]] | None = None,
    smr_pos: set[int] | None = None,
    mut_ranks: dict[int, int] | None = None,
    domain_cmds: list[str] | None = None,
    orient_cmd: str | None = None,
) -> list[str]:
    """Build ChimeraX render command list for the given `mode` and `chain`.

    `chain` plotted in model `#1`; other chains plotted in model `#2`.
    """
    smr_spec = f"#1/{chain}:{_smr_ranges_to_str(smr_regions)}" if smr_regions else None

    cmds = ["close session", f'open "{pdb_path}"']
    # Plot other chains in model #2
    if other_chains:
        cmds.append(f'open "{pdb_path}"')
    cmds.extend(
        [
            "set bgColor white",
            "graphics silhouettes true width 1 depthJump 0.1",
            "hide surfaces",
            "hide atoms",
            "hide cartoon",
            "label missing 0",
        ]
    )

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
    # Color mutated SMR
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
    if other_chains:
        cmds.append("cartoon style #2 modeHelix tube radius 0.8 width 0.3 thickness 0.3")
        for other_c, color in other_chains.items():
            cmds.extend([f"show #2/{other_c} cartoon", f"color #2/{other_c} {color}"])

    # Show and color any non-protein ligand
    if show_ligand:
        cmds.extend(
            [
                "show #1 & ligand atoms",
                "style #1 & ligand stick",
                f"color #1 & ligand {COLOR_LIGAND}",
                f"color #1 & nucleic-acid {COLOR_LIGAND}",
            ]
        )

    # Rotate protein to face viewer
    if orient_cmd:
        cmds.append(orient_cmd)
    # Set window size, view, and zoom; never clip protein
    cmds.extend(["windowsize 1000 1000", "view", "zoom 0.98", "view clip false"])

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
    loc: str = "upper right",  # Pass to AnchoredOffsetbox
    **kwargs: Any,  # Pass to AnchoredOffsetbox
) -> None:
    """Add the color legend for the residue `groups` by inside or outside SMR."""
    SIZE = 7

    rows: list[Artist] = []
    for title, (no_mut_color, palette) in groups.items():
        if title:
            rows.append(TextArea(title, textprops={"fontsize": SIZE, "fontweight": "bold"}))
        entries = [(no_mut_color, "No mut")]
        if palette is not None:
            mut_colors = _mut_colors(palette)
            entries.extend(
                [
                    (mut_colors[0], "Low mut"),
                    (mut_colors[(MUT_TIERS - 1) // 2], "Med mut"),
                    (mut_colors[MUT_TIERS - 1], "High mut"),
                ]
            )
        for color, label in entries:
            marker = DrawingArea(SIZE, SIZE)
            marker.add_artist(Rectangle((0, 0), SIZE, SIZE, facecolor=color, edgecolor="none"))
            text = TextArea(label, textprops={"fontsize": SIZE})
            rows.append(HPacker(children=[marker, text], sep=0.8 * SIZE, align="center"))

    legend = AnchoredOffsetbox(
        loc=loc,
        child=VPacker(children=rows, sep=0.5 * SIZE, align="left"),
        bbox_transform=ax.transAxes,
        frameon=False,
        pad=0.2,
        borderpad=0,
        **kwargs,
    )
    ax.add_artist(legend)
