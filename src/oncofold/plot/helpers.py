"""Helper functions for visualizations."""

import colorsys
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, HPacker, TextArea, VPacker
from matplotlib.patches import Circle, Rectangle
from scipy.spatial.transform import Rotation

from ..adapters import render_chimerax
from ..adapters.interpro import Domain
from ..adapters.pdb import PDB_CHAIN, PDB_RECORD, PDB_RES_NAME, PDB_RES_NUM, PDB_X, PDB_Y, PDB_Z
from ..core import Reference, Result
from ..services.build import resolve_entries

if TYPE_CHECKING:
    from matplotlib.artist import Artist


type DomainRow = tuple[int, list[Domain]]  # row index, list of domains
type SigColType = Literal["fdr_over_bg", "fdr_over_rest", "q_value"]


COLOR_REST = "#b4b4b4"
MUT_TIERS = 10  # Max mutation count tiers to show

AMINO_ACIDS = frozenset(
    [
        "ALA",
        "ARG",
        "ASN",
        "ASP",
        "CYS",
        "GLN",
        "GLU",
        "GLY",
        "HIS",
        "ILE",
        "LEU",
        "LYS",
        "MET",
        "PHE",
        "PRO",
        "SER",
        "THR",
        "TRP",
        "TYR",
        "VAL",
    ]
)
WATER = frozenset({"DOD", "HOH", "WAT"})
IONS = frozenset(
    {"BR", "CA", "CD", "CL", "CO", "CU", "FE", "FE2", "IOD", "K", "MG", "MN", "NA", "NI", "ZN"}
)


def _default_sig_col(result: Result) -> SigColType:
    """First non-empty significance column in `result.frame`."""
    sig_cols: tuple[SigColType, ...] = ("fdr_over_bg", "fdr_over_rest", "q_value")
    col: SigColType | None = next(
        (
            c
            for c in sig_cols
            if c in result.frame.columns and result.frame[c].null_count() < result.frame.height
        ),
        None,
    )
    if col is None:
        raise ValueError("No significance column found in `result.frame`.")

    return col


def _resolve_gene_entries(
    reference: Reference, gene: str
) -> tuple[Reference, str, str, int | None]:
    """Resolve the `Reference.entries` of a gene and collect."""
    gene_reference = resolve_entries(reference.subset(gene))
    entries_df = gene_reference.entries.collect(engine="streaming").drop_nulls(["gene", "uniprot"])
    if entries_df.is_empty():
        raise ValueError(f"{gene!r} not found in `reference.entries`.")
    gene, uniprot, length = entries_df.select("gene", "uniprot", "length").row(0)

    return gene_reference, gene, uniprot, length


def _sig_col_name(col: SigColType) -> str:
    """Convert to readable name for a significance column."""
    return {
        "fdr_over_bg": "FDR vs background",
        "fdr_over_rest": "FDR vs rest of protein",
        "q_value": "q-value",
    }[col]


def _neg_log10_label(col: SigColType) -> str:
    """Axis label for a `-log10` significance column."""
    return rf"$-\log_{{10}}$({_sig_col_name(col)})"


def _pack_domain_into_rows(
    domains: list[Domain],
    domain_stacking_n: int = 1,
) -> list[DomainRow]:
    """Greedily pack domains into rows."""
    if not domains:
        return []

    sorted_domains = sorted(domains, key=lambda d: (d[2], -(d[3] - d[2])))

    rows: list[DomainRow] = []
    for n in range(1, domain_stacking_n + 1):
        left_domains: list[Domain] = []
        current_row: list[Domain] = []

        for accession, name, start, end in sorted_domains:
            if not current_row or start > current_row[-1][3]:
                current_row.append((accession, name, start, end))
            else:
                left_domains.append((accession, name, start, end))

        rows.append((n, current_row))
        sorted_domains = left_domains

        if n >= domain_stacking_n or not sorted_domains:
            break

    return rows


def _domain_colors(accessions: Iterable[str], palette: str = "hls") -> dict[str, str]:
    """Map InterPro accessions to hex colors from a seaborn `palette`.

    Blue/violet to pink colors (hue 240-345) are removed from the palette to avoid visual conflicts
    with reserved colors.
    """
    accs = sorted(set(accessions))
    if not accs:
        return {}

    # Oversample colors
    rgb = sns.color_palette(palette, len(accs) * 2)
    hsv = [colorsys.rgb_to_hsv(r, g, b) for r, g, b in rgb]
    h, s, v = np.array([[h * 360, s, v] for h, s, v in hsv]).T

    mask = (h >= 240) & (h <= 345) & (s >= 0.15) & (v > 0.1)
    clean = [c for c, m in zip(rgb, mask, strict=True) if not m] or list(rgb)

    # Spread picks to avoid same color for adjacent domains
    picks = np.linspace(0, len(clean) - 1, len(accs)).round().astype(int)

    return dict(zip(accs, sns.color_palette([clean[i] for i in picks]).as_hex(), strict=True))


def _rank_muts_per_pos(maf: pl.DataFrame, mut_tiers: int) -> dict[int, int]:
    """Bin mutated positions into `mut_tiers` tiers by mutation counts, ranked across the gene.

    Tiers range from 1 to `mut_tiers` by dense rank of mutation counts.
    Lowest count is tier 1 and the highest is `mut_tiers` (1 if all counts are equal).
    Equal counts have the same tier.
    """
    muts = (
        maf.drop_nulls(["aa_pos"])
        .group_by("aa_pos")
        .agg(n=pl.len())
        .sort(["n", "aa_pos"], descending=False)
    )
    if muts.is_empty():
        return {}

    tiers = {}
    tiers.update(
        {
            int(row["aa_pos"]): int(row["tier"])
            for row in muts.with_columns(
                tier=(
                    (pl.col("n").rank("dense") - 1) * (mut_tiers - 1) / (pl.col("n").n_unique() - 1)
                )
                .round(mode="half_away_from_zero")
                .fill_nan(0)
                + 1
            )
            .select("aa_pos", "tier")
            .iter_rows(named=True)
        }
    )

    return tiers


def _render_structure(
    pdb_text: str,
    cmds: list[str],
    chain: str,
    smr_pos: set[int],
    show_ligand: bool,
    ax: Axes | None = None,
    n_models: int = 1,
    pixel_size: float | None = None,
) -> Axes:
    """Render ChimeraX commands and draw into Axes.

    Arguments are inherited from `prot3d` and `cloud`.
    """
    orient_cmd = _build_rotate_cmd(pdb_text, smr_pos, chain, show_ligand)
    cmds = [*cmds, *([orient_cmd] if orient_cmd else [])]

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_pdb = Path(tmp_dir) / "oncofold.pdb"
        tmp_pdb.write_text(pdb_text)
        tmp_png = Path(tmp_dir) / "oncofold.png"
        render_chimerax(
            [
                "close session",
                *[f'open "{tmp_pdb}"'] * n_models,
                "set bgColor white",
                "graphics silhouettes true width 1 depthJump 0.1",
                "hide surfaces",
                "hide atoms",
                "hide cartoon",
                "label missing 0",
                *cmds,
                "windowsize 1000 1000",
                "view",
                "zoom 0.98",
                "view clip false",
            ],
            out=tmp_png,
            pixel_size=pixel_size,
        )
        img = _crop_chimerax_padding(mpimg.imread(tmp_png))

    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(img)
    ax.set_axis_off()

    return ax


def _build_rotate_cmd(
    pdb_text: str, smr_pos: set[int], chain: str, include_ligand: bool = False
) -> str | None:
    """Build ChimeraX `turn` command to rotate the protein to face the viewer."""
    oriented = _compute_optimal_rotation(pdb_text, smr_pos, chain, include_ligand)
    if oriented is None:
        return None
    rotation, centroid = oriented

    rot_vec = rotation.as_rotvec(degrees=True)
    angle = float(np.linalg.norm(rot_vec))
    if angle < 1:
        return None

    ax, ay, az = rot_vec / angle
    cx, cy, cz = centroid
    return (
        f"turn {ax:.4f},{ay:.4f},{az:.4f} {angle:.2f} "
        f"center {cx:.3f},{cy:.3f},{cz:.3f} coordinateSystem #1"
    )


def _compute_optimal_rotation(
    pdb_text: str, smr_pos: set[int], chain: str, include_ligand: bool = False
) -> tuple[Rotation, np.ndarray] | None:
    """Compute the rotation that turns the SMR and ligand (if present) to face the viewer (+Z).

    The sum of the unit vectors from the protein centroid to the SMR centroid
    (and to the ligand centroid, if included) points along +Z.

    Ligand/complex refers to HETATM records or non-protein ATOM records,
    excluding `WATER` and `IONS`.

    Returns:
        The rotation and the protein centroid it turns about.
        None if protein is absent or the SMR/ligand is concentric with it.
    """
    protein: list[tuple[float, float, float]] = []
    smr: list[tuple[float, float, float]] = []
    ligand: list[tuple[float, float, float]] = []
    for line in pdb_text.splitlines():
        rec = line[PDB_RECORD]
        if not rec.startswith(("ATOM", "HETATM")) or len(line) < PDB_Z.stop:
            continue
        try:
            xyz = (float(line[PDB_X]), float(line[PDB_Y]), float(line[PDB_Z]))
        except ValueError:
            continue
        res_name = line[PDB_RES_NAME].strip()
        is_amino_acid = rec.startswith("ATOM") and res_name in AMINO_ACIDS
        if is_amino_acid and line[PDB_CHAIN] != chain:
            continue
        if is_amino_acid:  # Protein/SMR atoms
            protein.append(xyz)
            try:
                if int(line[PDB_RES_NUM]) in smr_pos:
                    smr.append(xyz)
            except ValueError:
                pass
        elif include_ligand and res_name not in WATER | IONS:  # Ligand/complex atoms
            ligand.append(xyz)

    if not protein:
        return None
    centroid = np.array(protein).mean(0)

    dirs = []
    for coord in (smr, ligand):
        if not coord:
            continue
        vec = np.array(coord).mean(0) - centroid
        norm = float(np.linalg.norm(vec))
        if norm > 1e-6:
            dirs.append(vec / norm)
    if not dirs:
        return None  # SMR/ligand concentric with the protein
    view_dir = np.sum(dirs, axis=0)
    if float(np.linalg.norm(view_dir)) < 1e-6:
        return None

    # Minimal rotation needed
    return Rotation.align_vectors([(0, 0, 1)], [view_dir])[0], centroid


def _crop_chimerax_padding(img: np.ndarray) -> np.ndarray:
    """Crop transparent margins from a ChimeraX rendered plot.

    Remove all padding rows and columns with only transparent pixels.
    """
    drawn_alpha_mask = img[..., 3] > 0

    rows = np.flatnonzero(drawn_alpha_mask.any(axis=1))
    cols = np.flatnonzero(drawn_alpha_mask.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        return img

    img = np.dstack([img[..., :3], drawn_alpha_mask])

    return img[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]


def _set_color_legend(
    ax: Axes,
    groups: Mapping[str, Sequence[tuple[str, str] | tuple[str, str, float]]],
    **kwargs: Any,  # Pass to AnchoredOffsetbox
) -> None:
    """Add color legends based on `groups`.

    `groups` are `(color, label)` squares or `(color, label, radius)` circles.
    """
    SIZE = 7
    circle_r = max((e[2] for es in groups.values() for e in es if len(e) == 3), default=0)

    rows: list[Artist] = []
    for title, entries in groups.items():
        if title:
            rows.append(TextArea(title, textprops={"fontsize": SIZE, "fontweight": "bold"}))
        for color, label, *radius in entries:
            if radius:
                marker = DrawingArea(2 * circle_r, 2 * circle_r)
                marker.add_artist(
                    Circle((circle_r, circle_r), radius[0], facecolor=color, edgecolor="none")
                )
            else:
                marker = DrawingArea(SIZE, SIZE)
                marker.add_artist(Rectangle((0, 0), SIZE, SIZE, facecolor=color, edgecolor="none"))
            text = TextArea(label, textprops={"fontsize": SIZE})
            rows.append(HPacker(children=[marker, text], sep=0.8 * SIZE, align="center"))

    box_kws: dict[str, Any] = {
        "loc": "upper left",
        "bbox_to_anchor": (1.01, 1.01),
        "bbox_transform": ax.transAxes,
        "frameon": False,
        "pad": 0.2,
        "borderpad": 0,
    }
    box_kws.update(kwargs)
    legend = AnchoredOffsetbox(
        child=VPacker(children=rows, sep=0.5 * SIZE, align="left"), **box_kws
    )
    ax.add_artist(legend)
