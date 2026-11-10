"""Annotate MAF rows with per-residue SMR context."""

import logging
import weakref
from collections.abc import Collection
from warnings import warn

import polars as pl
from Bio.Seq import reverse_complement, translate

from .models import Mutation, Reference
from .schemas import MUTATION_COLUMNS

logger = logging.getLogger(__name__)


def annotate(mutation: Mutation, reference: Reference) -> pl.LazyFrame:
    """Annotate a MAF with protein coordinates and SMR information.

    Only SNVs are considered. Synonymous mutations are dropped; see `_drop_synonymous`.

    When building mutation-protein coordinates from HGVSp/HGVSp_Short columns,
    positions over protein length are dropped with warning.

    Args:
        mutation: `Mutation` object to annotate.
        reference: `Reference` object to use for annotation.

    Returns:
        `pl.LazyFrame` with `Mutation.frame` columns OncoFold uses, plus:

        | `Hugo_Symbol`: Hugo Symbol
        | `Start_Position`: Start position
        | `End_Position`: End position
        | `HGVSp`, `HGVSp_Short`: Protein change (if present)
        | `uniprot`: UniProt accession
        | `aa_pos`: Amino acid position
        | `background_rate`: Background rate (if `Reference.props` is provided)
        | `state`: SMR state (if `Reference.props` is provided)
        | `in_smr`: Whether the mutation is in SMR (if `Reference.props` is provided)
    """
    # Check the cache
    if ((ref_id := id(reference)) in mutation._annotated) and (
        mutation._annotated[ref_id][0]() is reference
    ):
        return mutation._annotated[ref_id][1]

    mutation_cols = mutation.frame.collect_schema().names()
    hgvsp_col = next((c for c in ("HGVSp", "HGVSp_Short") if c in mutation_cols), None)

    # Keep only SNVs
    mutation_subset = mutation.frame.filter(pl.col("Start_Position") == pl.col("End_Position"))
    if all(c in mutation_cols for c in ("Reference_Allele", "Tumor_Seq_Allele2")):
        mutation_subset = mutation_subset.filter(
            pl.when(
                pl.col("Reference_Allele").str.contains("^[ACGT]$")
                & pl.col("Tumor_Seq_Allele2").str.contains("^[ACGT]$")
                & (pl.col("Reference_Allele") != pl.col("Tumor_Seq_Allele2"))
            )
            .then(True)
            .otherwise(False)
        )

    maps = dict(reference.entries.select("gene", "uniprot").collect().iter_rows())
    mutation_subset = mutation_subset.with_columns(
        uniprot=pl.col("Hugo_Symbol")
        .str.split(";")
        .list.first()
        .replace_strict(maps, default=None),
    )

    # HGVSp supplement to reference.coords
    hgvsp = None
    if hgvsp_col is not None:
        hgvsp = (
            mutation_subset.with_columns(
                aa_pos=pl.col(hgvsp_col).str.extract(r"p\.[A-Za-z*]+(\d+)").cast(pl.Int64),
            )
            .drop_nulls(["uniprot", "aa_pos"])
            .group_by(["uniprot", "aa_pos"])
            .agg(genome_pos=pl.col("Start_Position").unique().sort())
        )
        if reference.coords is not None:
            hgvsp = hgvsp.join(
                reference.coords.select("uniprot").unique(), on="uniprot", how="anti"
            )

        if "length" in reference.entries.collect_schema().names():
            hgvsp = hgvsp.join(
                reference.entries.select("uniprot", "length"), on="uniprot", how="left"
            )
            overflow = (pl.col("aa_pos") > pl.col("length")).fill_null(False)

            dropped = hgvsp.filter(overflow).select("uniprot").unique().collect()
            if dropped_list := dropped["uniprot"].sort().to_list():
                warn(
                    f"Dropped HGVSp positions over protein length: {', '.join(dropped_list)}.",
                    stacklevel=2,
                )

            hgvsp = hgvsp.filter(~overflow).drop("length")

    coords = reference.coords
    if hgvsp is not None:
        coords = hgvsp if coords is None else pl.concat([coords, hgvsp], how="diagonal_relaxed")
    if coords is None:
        raise ValueError(
            "Mutation-protein coordinates annotation cannot be done. "
            "Either ensure `Reference.coords` is not `None` or `Mutation.frame` has "
            "`HGVSp` or `HGVSp_Short` columns."
        )

    annotated_frame = mutation_subset.join(
        coords.with_columns(genome_pos_copy=pl.col("genome_pos")).explode(
            "genome_pos_copy", empty_as_null=True
        ),
        how="left",
        left_on=["uniprot", "Start_Position"],
        right_on=["uniprot", "genome_pos_copy"],
    ).drop_nulls("aa_pos")

    if reference.props is not None:
        annotated_frame = annotated_frame.join(
            reference.props,
            how="left",
            left_on=["uniprot", "aa_pos"],
            right_on=["uniprot", "aa_pos"],
        ).with_columns(in_smr=pl.col("state") > 0)

    # Cache the result
    asking_cols = [
        *list(MUTATION_COLUMNS),
        mutation.sample_col,
        "HGVSp",
        "HGVSp_Short",
        "uniprot",
        "aa_pos",
        "background_rate",
        "state",
        "in_smr",
    ]
    keep_cols = [c for c in asking_cols if c in annotated_frame.collect_schema().names()]
    annotated_frame = (
        _drop_synonymous(annotated_frame.collect(engine="streaming"), mutation.silent_classes)
        .select(keep_cols)
        .lazy()
    )
    mutation._annotated[ref_id] = (weakref.ref(reference), annotated_frame)
    weakref.finalize(reference, mutation._annotated.pop, ref_id, None)

    return annotated_frame


def _drop_synonymous(
    annotated: pl.DataFrame, silent_classes: Collection[str] | None
) -> pl.DataFrame:
    """Drop protein-level synonymous mutations.

    Whether a SNV is synonymous is determined in the following order:

    | `HGVSp` or `HGVSp_Short`: same amino acid on both sides, or `=`
    | Atlas `codon`: the codon with `Tumor_Seq_Allele2` swapped in codes the same amino acid;
        needs `Reference_Allele` to match the codon and all three `genome_pos` in codon order
    | `Variant_Classification`: value in `silent_classes` if provided

    SNVs that no source can classify are kept.
    """
    cols = annotated.collect_schema().names()
    sources: dict[str, pl.Expr] = {}

    # Via HGVSp or HGVSp_Short
    if hgvsp_col := next((c for c in ("HGVSp", "HGVSp_Short") if c in cols), None):
        aa = pl.col(hgvsp_col).str.extract_groups(r"^p\.\(?([A-Za-z*]+)\d+([A-Za-z*]+)\)?$")
        sources[hgvsp_col] = (
            pl.when(pl.col(hgvsp_col).str.contains("=|%3D"))
            .then(True)
            .otherwise(aa.struct.field("1") == aa.struct.field("2"))
        )

    # Via Atlas codon
    codon_cols = ["Start_Position", "genome_pos", "codon", "Reference_Allele", "Tumor_Seq_Allele2"]
    if set(codon_cols) <= set(cols) and annotated["codon"].is_not_null().any():

        def silent_by_codon(r: dict) -> bool | None:
            """Check if the SNV is silent by codon."""
            pos, codon, ref, alt = (
                r["genome_pos"],
                r["codon"],
                r["Reference_Allele"],
                r["Tumor_Seq_Allele2"],
            )
            if codon is None or pos is None or len(pos) != 3 or r["Start_Position"] not in pos:
                return None
            i = pos.index(r["Start_Position"])
            if pos[0] > pos[2]:  # gene on the reverse strand
                ref, alt = reverse_complement(ref), reverse_complement(alt)
            codon = codon.upper()
            if codon[i] != ref:
                return None
            return translate(codon) == translate(codon[:i] + alt + codon[i + 1 :])

        sources["codon"] = pl.struct(codon_cols).map_elements(
            silent_by_codon, return_dtype=pl.Boolean
        )

    # Via Variant_Classification
    if silent_classes and "Variant_Classification" in cols:
        sources["Variant_Classification"] = pl.col("Variant_Classification").is_in(
            list(silent_classes)
        )

    if not sources:
        warn(f"Unable to tell whether {annotated.height} SNVs are silent; keep them.", stacklevel=4)
        return annotated
    annotated = annotated.with_columns(_silent=pl.coalesce(list(sources.values())))

    if n_unknown := annotated.filter(pl.col("_silent").is_null()).height:
        warn(f"Unable to tell whether {n_unknown} SNVs are silent; keep them.", stacklevel=4)

    return annotated.filter(~pl.col("_silent").fill_null(False)).drop("_silent")
