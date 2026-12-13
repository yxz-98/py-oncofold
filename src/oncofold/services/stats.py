"""Cohort statistics: enrich and compare."""

import polars as pl

from ..core import CompareResult, EnrichResult, Mutation, Reference
from ..core.annotation import annotate
from ..core.stats import compare_stats, enrich_stats


def enrich(mutation: Mutation, reference: Reference) -> EnrichResult:
    """Test whether a cohort's mutations are enriched in each protein's highlighted regions.

    Args:
        mutation: `Mutation` object to test.
        reference: `Reference` object for annotation and highlighted regions.

    Returns:
        EnrichResult: One protein per row with columns:

        | uniprot
        | gene
        | fold_change
        | log2fc
        | p_over_bg
        | p_over_rest
        | fdr_over_bg
        | fdr_over_rest
    """
    if reference.props is None:
        raise ValueError("`Reference.props` must be provided to perform enrichment test.")

    annotated = annotate(mutation, reference).collect()

    entries = (
        (
            reference.entries.with_columns(length=pl.lit(None, dtype=pl.Int64))
            if "length" not in reference.entries.collect_schema().names()
            else reference.entries
        )
        .select("uniprot", "gene", "length")
        .unique(maintain_order=True)
        .collect(engine="streaming")
    )

    props = (
        reference.props.with_columns(background_rate=pl.lit(None, dtype=pl.Float64))
        if "background_rate" not in reference.props.collect_schema().names()
        else reference.props
    ).collect(engine="streaming")

    return enrich_stats(annotated, entries, props)


def compare(
    mutation_a: Mutation,
    mutation_b: Mutation,
    reference: Reference,
    label_a: str | None = None,
    label_b: str | None = None,
) -> CompareResult:
    """Compare two cohorts' mutation rates in highlighted regions per protein.

    Args:
        mutation_a: `Mutation` object to test.
        mutation_b: `Mutation` object to test.
        reference: `Reference` object for annotation and highlighted regions.
        label_a: Optional label for the first cohort.
        label_b: Optional label for the second cohort.

    Returns:
        CompareResult: One protein per row with columns:

        | uniprot
        | gene
        | n_smr_{label_a}, n_smr_{label_b}
        | n_gene_{label_a}, n_gene_{label_b}
        | rate_{label_a}, rate_{label_b}
        | fold_change
        | log2fc
        | p_value
        | q_value
    """
    if reference.props is None:
        raise ValueError("`Reference.props` must be provided to perform comparison test.")

    label_a = label_a or mutation_a.label or "A"
    label_b = label_b or mutation_b.label or "B"
    if label_a == label_b:
        raise ValueError(
            f"Both cohorts are labelled '{label_a}'. Provide distinct `label_a` and `label_b`."
        )

    return compare_stats(
        annotate(mutation_a, reference).collect(),
        annotate(mutation_b, reference).collect(),
        reference.entries.select("uniprot", "gene").unique().collect(engine="streaming"),
        reference.props.select("uniprot", "state").collect(engine="streaming"),
        mutation_a.sample_col,
        mutation_b.sample_col,
        label_a,
        label_b,
    )
