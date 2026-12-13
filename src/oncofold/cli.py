"""OncoFold command line: shortcuts to the stats and plots with default arguments."""

import dataclasses
from pathlib import Path

import cyclopts
import matplotlib.pyplot as plt

from . import plot
from .adapters import AlphaFoldLoader, AtlasLoader, MAFLoader, PDBeLoader, PDBLoader
from .plot.helpers import _resolve_gene_entries
from .plot.prot3d import Mode
from .services import stats
from .services.build import build_mutation, build_reference

app = cyclopts.App(name="oncofold")


@app.command
def enrich(
    maf: Path,
    *,
    atlas: Path | None = None,
    genes: list[str] | None = None,
    out: Path = Path("enrich.csv"),
) -> None:
    """Test whether a cohort's mutations are enriched in each protein's highlighted regions.

    Args:
        maf: MAF file of the cohort.
        atlas: Atlas file. None loads the default atlas.
        genes: Hugo symbols to keep.
        out: CSV file to write.
    """
    stats.enrich(
        build_mutation(MAFLoader(), maf, genes=genes),
        build_reference(AtlasLoader(), atlas),
    ).save(out)


@app.command
def compare(
    maf_a: Path,
    maf_b: Path,
    *,
    label_a: str | None = None,
    label_b: str | None = None,
    atlas: Path | None = None,
    genes: list[str] | None = None,
    sample_col: str = "Tumor_Sample_Barcode",
    out: Path = Path("compare.csv"),
) -> None:
    """Compare two cohorts' mutation rates in highlighted regions per protein.

    Args:
        maf_a: MAF file of cohort A.
        maf_b: MAF file of cohort B.
        label_a: Name of cohort A. `None` uses the file name.
        label_b: Name of cohort B. `None` uses the file name.
        atlas: Atlas file. None loads the default atlas.
        genes: Hugo symbols to keep.
        sample_col: Column holding the sample identifiers.
        out: CSV file to write.
    """
    stats.compare(
        build_mutation(MAFLoader(), maf_a, genes=genes, sample_col=sample_col, label=label_a),
        build_mutation(MAFLoader(), maf_b, genes=genes, sample_col=sample_col, label=label_b),
        build_reference(AtlasLoader(), atlas),
    ).save(out)


@app.command
def volcano(
    maf: Path,
    *,
    atlas: Path | None = None,
    genes: list[str] | None = None,
    out: Path = Path("volcano.png"),
) -> None:
    """Volcano plot of `enrich` on one cohort.

    Args:
        maf: MAF file of the cohort.
        atlas: Atlas file. None loads the default atlas.
        genes: Hugo symbols to keep.
        out: PNG file to write.
    """
    plot.volcano(
        stats.enrich(
            build_mutation(MAFLoader(), maf, genes=genes),
            build_reference(AtlasLoader(), atlas),
        )
    )
    _save_figure(out)


@app.command
def barplot(
    maf: Path,
    *,
    atlas: Path | None = None,
    genes: list[str] | None = None,
    out: Path = Path("barplot.png"),
) -> None:
    """Bar plot of significant genes from `enrich` on one cohort.

    Args:
        maf: MAF file of the cohort.
        atlas: Atlas file. None loads the default atlas.
        genes: Hugo symbols to keep.
        out: PNG file to write.
    """
    plot.barplot(
        stats.enrich(
            build_mutation(MAFLoader(), maf, genes=genes),
            build_reference(AtlasLoader(), atlas),
        )
    )
    _save_figure(out)


@app.command
def lollipop(
    maf: Path,
    gene: str,
    *,
    atlas: Path | None = None,
    show_chords: bool = True,
    chord_all_positions: bool = False,
    out: Path = Path("lollipop.png"),
) -> None:
    """Lollipop plot with highlighted regions and domains for one gene.

    Args:
        maf: MAF file of the cohort.
        gene: Hugo symbol or UniProt accession to plot.
        atlas: Atlas file. None loads the default atlas.
        show_chords: Whether to show chords connecting positions in contact in 3D space.
        chord_all_positions: Whether to connect all residue positions in contact.
            False connects only mutated positions.
        out: PNG file to write.
    """
    plot.lollipop(
        build_mutation(MAFLoader(), maf),
        build_reference(AtlasLoader(), atlas),
        gene,
        show_chords=show_chords,
        chord_all_positions=chord_all_positions,
    )
    _save_figure(out)


@app.command
def prot3d(
    maf: Path,
    gene: str,
    *,
    mode: Mode = "envelope",
    struct: str = "alphafold",
    chain: str = "A",
    atlas: Path | None = None,
    out: Path = Path("prot3d.png"),
) -> None:
    """3D structure of one gene with highlighted regions and mutations.

    Args:
        maf: MAF file of the cohort.
        gene: Hugo symbol or UniProt accession to plot.
        mode: Rendering mode: "envelope", "cartoon", or "cloud".
        struct: The structure to plot by:

            | "alphafold": AlphaFold predicted structure
            | "pdbe": PDBe experimental structure
            | PDB ID, file path or URL; `.pdb` and `.ent` files load as PDB, others as PDBx/mmCIF

        chain: Chain that holds the gene's protein in a PDB ID, file or URL.
            If `struct` is a PDB ID, used only if PDBe cannot find the protein's chain.
            Ignored for "alphafold" and "pdbe", which pick the chain automatically.
        atlas: Atlas file. None loads the default atlas.
        out: PNG file to write.
    """
    reference = build_reference(AtlasLoader(), atlas)

    match struct:
        case "alphafold":
            loader = AlphaFoldLoader()
        case "pdbe":
            loader = PDBeLoader()
        case _:
            uniprot = _resolve_gene_entries(reference, gene)[2]
            reference = dataclasses.replace(reference, structs={uniprot: struct})
            loader = (
                PDBLoader(chain=chain)
                if struct.lower().endswith((".pdb", ".ent"))
                else PDBeLoader(chain=chain)
            )

    plot.prot3d(
        build_mutation(MAFLoader(), maf),
        reference,
        gene,
        mode=mode,
        loader=loader,
    )
    _save_figure(out)


def _save_figure(out: Path, dpi: int = 600) -> None:
    """Save figure to file."""
    plt.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close()
