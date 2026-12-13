"""Helper functions for visualizations."""

import colorsys
import tempfile
import warnings
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.colors import to_rgb
from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, HPacker, TextArea, VPacker
from matplotlib.patches import Circle, Rectangle
from scipy.spatial import KDTree
from scipy.spatial.transform import Rotation

from ..adapters import render_chimerax
from ..adapters.chimerax import SAVE_CMDS, SAVE_SIZE
from ..adapters.interpro import Domain
from ..core import Reference, Result, Structure
from ..services.build import resolve_entries

if TYPE_CHECKING:
    from matplotlib.artist import Artist


type DomainRow = tuple[int, list[Domain]]  # row index, list of domains
type SigColType = Literal["fdr_over_bg", "fdr_over_rest", "q_value"]


COLOR_REST = "#b4b4b4"
MUT_TIERS = 10  # Max mutation count tiers to show

WATER = frozenset({"DOD", "HOH", "WAT"})

# Label positioning markers
MARKER_RADIUS = 0.5  # Angstroms
MARKER_LEVELS = 8  # Color levels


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


def _parse_residues(atoms: pl.DataFrame, chain: str) -> set[int]:
    """Parse amino acid residue positions of `chain` from CA atoms."""
    return set(
        atoms.filter(
            pl.col("in_peptide") & (pl.col("atom_name") == "CA") & (pl.col("chain") == chain)
        )["res_num"]
    )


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


def _domain_rgb(
    pos: int, domains: Sequence[Domain], domain_colors: Mapping[str, str]
) -> np.ndarray:
    """Get the RGB color of the first domain in `domains` that holds residue at a position.

    Returns gray if none.
    """
    color = next(
        (domain_colors[acc] for acc, _, start, end in domains if start <= pos <= end), COLOR_REST
    )

    return np.array(to_rgb(color))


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


def _select_ligands(atoms: pl.DataFrame, chain: str, ligands: bool | list[str]) -> pl.DataFrame:
    """Select atoms of the ligands to draw and turn the view toward."""
    residue_cols = ["chain", "res_num", "res_name"]
    ligand_atoms = atoms.filter(
        (pl.col("record") == "HETATM")
        & ~pl.col("res_name").is_in(list(WATER))
        & ~pl.col("in_peptide")
    )

    if isinstance(ligands, bool):
        on_chain = ligand_atoms.filter(
            (pl.col("chain") == chain) & (pl.len().over(residue_cols) > 1)
        )
        return on_chain if ligands else atoms.clear()

    selected = []
    missing = []
    for entry in ligands:
        res_chain, sep, res_num = entry.partition(":")
        found = ligand_atoms.filter(
            (pl.col("chain") == res_chain) & (pl.col("res_num") == int(res_num))
            if sep
            else (pl.col("chain") == chain) & (pl.col("res_name") == entry)
        )
        if found.is_empty():
            missing.append(entry)
            continue

        selected.append(found)

    if missing:
        warnings.warn(
            f"Skipping missing ligands: {missing}.",
            stacklevel=3,
        )

    return pl.concat([atoms.clear(), *selected]).unique(maintain_order=True)


def _render_structure(
    structure: Structure,
    cmds: list[str],
    smr_pos: set[int],
    ligand_atoms: pl.DataFrame,
    n_models: int = 1,
    pixel_size: float | None = None,
    label_residues: Collection[int] = (),
    extra_cmds: Sequence[str] = (),
    post_view_cmds: Sequence[str] = (),
    ax: Axes | None = None,
) -> tuple[Axes, dict[int, tuple[float, float]]]:
    """Render ChimeraX commands and draw into Axes.

    Arguments are inherited from `prot3d` and `_cloud`; `ligand_atoms` from `_select_ligands`.

    Returns:
        The Axes and pixel positions of each `label_residues` CA.
    """
    orient_cmd = _build_rotate_cmd(structure.atoms, structure.chain, smr_pos, ligand_atoms)
    cmds = [*cmds, *([orient_cmd] if orient_cmd else []), *extra_cmds]

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_struct = Path(tmp_dir) / f"oncofold.{structure.fmt}"
        tmp_struct.write_text(structure.struct)
        tmp_png = Path(tmp_dir) / "oncofold.png"
        tmp_markers = Path(tmp_dir) / "oncofold_markers.png"

        label_residues = sorted(label_residues)
        if len(label_residues) > MARKER_LEVELS**3:
            raise ValueError(f"Cannot label more than {MARKER_LEVELS**3} residues.")
        marker_cmds = []
        if label_residues:
            spec = f"#1/{structure.chain}:{','.join(map(str, label_residues))}@CA"
            size = SAVE_SIZE if pixel_size is None else f"pixelSize {pixel_size}"
            marker_cmds = [
                SAVE_CMDS.format(out_path=tmp_png, size=size),  # The plot itself
                "hide #* target acsp",
                "transparency #* 0 target a",
                "material ambientReflectivity 1",
                "lighting flat ambientIntensity 1 ambientColor white",
                "lighting depthCue false",
                "graphics silhouettes false",
                f"show {spec} atoms",
                f"style {spec} sphere",
                f"size {spec} atomRadius {MARKER_RADIUS}",
                *(
                    f"color #1/{structure.chain}:{res}@CA {_marker_color(i)} target a"
                    for i, res in enumerate(label_residues)
                ),
            ]

        render_chimerax(
            [
                "close session",
                "camera mono",
                "lighting default",
                "material default",
                *[f'open "{tmp_struct}" maxModels 1'] * n_models,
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
                *post_view_cmds,
                *marker_cmds,
            ],
            out=tmp_markers if label_residues else tmp_png,
            pixel_size=pixel_size,
        )
        raw = mpimg.imread(tmp_png)
        marks = mpimg.imread(tmp_markers) if label_residues else None
    img, top, left = _crop_chimerax_padding(raw)

    # Locate probe positions
    probes: dict[int, tuple[float, float]] = {}
    if marks is not None:
        rows, cols = np.nonzero(marks[..., 3] == 1)
        colors = [to_rgb(_marker_color(i)) for i in range(len(label_residues))]
        _, nearest = KDTree(colors).query(
            marks[rows, cols, :3], p=np.inf, distance_upper_bound=0.5 / MARKER_LEVELS
        )
        for i, res in enumerate(label_residues):
            if (hit := nearest == i).any():
                probes[res] = (
                    float(np.median(cols[hit])) - left,
                    float(np.median(rows[hit])) - top,
                )
        if hidden := [res for res in label_residues if res not in probes]:
            warnings.warn(f"Skipping labels of residues not found: {hidden}.", stacklevel=3)

    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(img)
    ax.set_axis_off()

    return ax, probes


def _marker_color(i: int) -> str:
    """Convert a marker index to a hex color."""
    step = 256 // MARKER_LEVELS
    digits = (i // MARKER_LEVELS**2, i // MARKER_LEVELS % MARKER_LEVELS, i % MARKER_LEVELS)
    return "#" + "".join(f"{d * step + step // 2:02x}" for d in digits)


def _build_rotate_cmd(
    atoms: pl.DataFrame, chain: str, smr_pos: set[int], ligand_atoms: pl.DataFrame
) -> str | None:
    """Build ChimeraX `turn` command to rotate the protein to face the viewer."""
    oriented = _compute_optimal_rotation(atoms, chain, smr_pos, ligand_atoms)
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
    atoms: pl.DataFrame, chain: str, smr_pos: set[int], ligand_atoms: pl.DataFrame
) -> tuple[Rotation, np.ndarray] | None:
    """Compute the rotation that turns the SMR and ligands (if any) to face the viewer (+Z).

    The sum of the unit vectors from the protein centroid to the SMR centroid
    and to the centroid of `ligand_atoms` selected by `_select_ligands` points along +Z.

    Returns:
        The rotation and the protein centroid it turns about.
        None if protein is absent or the SMR/ligand is concentric with it.
    """
    xyz = ["x", "y", "z"]
    # Protein/SMR atoms
    protein = atoms.filter(pl.col("in_peptide") & (pl.col("chain") == chain))
    smr = protein.filter(pl.col("res_num").is_in(list(smr_pos)))

    if protein.is_empty():
        return None
    centroid = protein.select(xyz).to_numpy().mean(0)

    dirs = []
    for coord in (smr, ligand_atoms):
        if coord.is_empty():
            continue
        vec = coord.select(xyz).to_numpy().mean(0) - centroid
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


def _crop_chimerax_padding(img: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Crop transparent margins from a ChimeraX rendered plot.

    Remove all padding rows and columns with only transparent pixels.
    Returns the cropped image and the row and column removed top and left of it.
    """
    drawn_alpha_mask = img[..., 3] > 0

    rows = np.flatnonzero(drawn_alpha_mask.any(axis=1))
    cols = np.flatnonzero(drawn_alpha_mask.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        return img, 0, 0

    img = np.dstack([img[..., :3], drawn_alpha_mask])

    return img[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1], int(rows[0]), int(cols[0])


def _set_color_legend(
    ax: Axes,
    groups: Mapping[str, Sequence[tuple[str, str] | tuple[str, str, float]]],
    horizontal: bool = False,
    **kwargs: Any,  # Pass to AnchoredOffsetbox
) -> None:
    """Add color legends based on `groups`.

    `groups` are `(color, label)` squares or `(color, label, radius)` circles.
    """
    SIZE = 7
    circle_r = max((e[2] for es in groups.values() for e in es if len(e) == 3), default=0)

    rows: list[Artist] = []
    for title, entries in groups.items():
        heads = (
            [TextArea(title, textprops={"fontsize": SIZE, "fontweight": "bold"})] if title else []
        )
        cells: list[Artist] = []
        for color, label, *radius in entries:
            if radius:
                r = radius[0] if horizontal else circle_r
                swatch = DrawingArea(2 * r, 2 * r)
                swatch.add_artist(Circle((r, r), radius[0], facecolor=color, edgecolor="none"))
            else:
                swatch = DrawingArea(SIZE, SIZE)
                swatch.add_artist(Rectangle((0, 0), SIZE, SIZE, facecolor=color, edgecolor="none"))
            text = TextArea(label, textprops={"fontsize": SIZE})
            if radius and horizontal:
                cells.append(VPacker(children=[swatch, text], sep=0.3 * SIZE, align="center"))
            else:
                cells.append(HPacker(children=[swatch, text], sep=0.8 * SIZE, align="center"))

        if horizontal:
            align = "bottom" if any(len(e) == 3 for e in entries) else "center"
            rows.append(HPacker(children=[*heads, *cells], sep=1.5 * SIZE, align=align))
        else:
            rows.extend([*heads, *cells])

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
