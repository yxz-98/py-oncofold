"""OncoFold statistical tests."""

import logging
import math
from typing import cast
from warnings import warn

import numpy as np
import polars as pl
from scipy import stats
from statsmodels.stats.multitest import multipletests

from .models import CompareResult, EnrichResult

logger = logging.getLogger(__name__)


def enrich_stats(
    annotated: pl.DataFrame, entries: pl.DataFrame, props: pl.DataFrame
) -> EnrichResult:
    """Test whether cohort mutations are enriched in each gene's SMR.

    Runs two one-sided binomial tests per gene:
        | `p_over_bg`: enrichment vs the `background_rate` model.
        | `p_over_rest`: enrichment vs the SMR's length-share of the protein.

    Both condition on the gene's total mutation count (each mutation is one
    Bernoulli trial). Benjamini-Hochberg FDR is applied per p-value column.

    Args:
        annotated: Annotated mutations from `annotate`.
        entries: `Reference.entries` as a DataFrame.
        props: `Reference.props` as a DataFrame.

    Returns:
        `EnrichResult`: One protein per row with columns `uniprot`, `gene`,
        `fold_change`, `log2fc`, `p_over_bg`, `p_over_rest`, `fdr_over_bg`
        and `fdr_over_rest`.
    """
    annotated = _drop_synonymous(annotated)
    props = props.with_columns(in_smr=pl.col("state") > 0)

    n_few_mut, n_no_smr, no_props, no_bg, no_length = 0, 0, [], [], []
    rows: list[dict] = []
    for uniprot, gene, length in entries.iter_rows():
        gene_mut = annotated.filter(pl.col("Hugo_Symbol") == gene)
        if gene_mut.is_empty() or len(gene_mut) < 2:
            n_few_mut += 1
            continue
        gene_res = props.filter(pl.col("uniprot") == uniprot)
        if gene_res.is_empty():
            no_props.append(gene)
            continue
        if not gene_res["in_smr"].any():
            n_no_smr += 1
            continue

        p_over_bg, fc = None, None
        bg = gene_res["background_rate"]
        if bg.null_count() == 0 and bg.sum() > 0:
            p_exp_bg = float(gene_res.filter("in_smr")["background_rate"].sum()) / float(
                gene_res["background_rate"].sum()
            )
            p_over_bg = _enrich_binomial(gene_mut, p_exp_bg)
            fc = _fold_change(gene_mut, gene_res)
        else:
            no_bg.append(gene)

        p_over_rest = None
        if length is not None:
            p_exp_gene = int(gene_res.filter("in_smr")["aa_pos"].n_unique()) / int(length)
            p_over_rest = _enrich_binomial(gene_mut, p_exp_gene)
        else:
            no_length.append(gene)

        rows.append(
            {
                "uniprot": uniprot,
                "gene": gene,
                "fold_change": fc,
                "log2fc": (
                    math.log2(fc) if fc is not None and fc > 0 and math.isfinite(fc) else None
                ),
                "p_over_bg": p_over_bg,
                "p_over_rest": p_over_rest,
            }
        )

    if n_few_mut:
        logger.info(f"Skipped {n_few_mut} genes with fewer than 2 placed mutations.")
    if n_no_smr:
        logger.info(f"Skipped {n_no_smr} genes without SMR.")
    if no_props:
        warn(f"Skipped {len(no_props)} genes without `props` rows: {no_props}.", stacklevel=3)
    if no_bg:
        warn(
            f"{len(no_bg)} genes lack `background_rate` or have it all zero; "
            f"their `p_over_bg`, `fdr_over_bg`, `fold_change` and `log2fc` are left empty.",
            stacklevel=3,
        )
    if no_length:
        warn(
            f"{len(no_length)} genes lack `length`; their `p_over_rest` and `fdr_over_rest` "
            f"are left empty: {no_length}.",
            stacklevel=3,
        )

    df = pl.DataFrame(
        rows,
        schema={
            "uniprot": pl.String,
            "gene": pl.String,
            "fold_change": pl.Float64,
            "log2fc": pl.Float64,
            "p_over_bg": pl.Float64,
            "p_over_rest": pl.Float64,
        },
    )

    # BH over the non-empty p-values
    for col in ["p_over_bg", "p_over_rest"]:
        fdr = pl.Series(f"fdr_{col.split('p_')[1]}", [None] * df.height, dtype=pl.Float64)
        fdr = fdr.scatter(
            df[col].is_not_null().arg_true(),
            multipletests(df[col].drop_nulls(), method="fdr_bh")[1],
        )
        df = df.with_columns(fdr)

    return EnrichResult(frame=df)


def compare_stats(
    annotated_a: pl.DataFrame,
    annotated_b: pl.DataFrame,
    entries: pl.DataFrame,
    props: pl.DataFrame,
    sample_col_a: str,
    sample_col_b: str,
    label_a: str,
    label_b: str,
) -> CompareResult:
    """Compare two cohorts at the protein level via a conditional Fisher test.

    For each gene, tests whether the fraction of gene-mutated patients whose
    mutations land in any of the gene's SMR regions differs between cohorts:
    `H0: P(mut in SMR | mut in gene, cohort A) = P(mut in SMR | mut in gene, cohort B)`

    Args:
        annotated_a: Annotated mutations from `annotate` for cohort a.
        annotated_b: Annotated mutations from `annotate` for cohort b.
        entries: `Reference.entries` as a DataFrame.
        props: `Reference.props` as a DataFrame.
        sample_col_a: Sample column of cohort a.
        sample_col_b: Sample column of cohort b.
        label_a: Label for cohort a.
        label_b: Label for cohort b.

    Returns:
        `CompareResult` with one row per protein.
    """
    annotated_a, annotated_b = _drop_synonymous(annotated_a), _drop_synonymous(annotated_b)

    def _smr_counts(df: pl.DataFrame, label: str, sample_col: str) -> pl.DataFrame:
        return (
            df.filter("in_smr")
            .group_by("Hugo_Symbol")
            .agg(pl.col(sample_col).n_unique().alias(f"n_smr_{label}"))
        )

    def _gene_counts(df: pl.DataFrame, label: str, sample_col: str) -> pl.DataFrame:
        return df.group_by("Hugo_Symbol").agg(
            pl.col(sample_col).n_unique().alias(f"n_gene_{label}")
        )

    merged = (
        _smr_counts(annotated_a, label_a, sample_col_a)
        .join(
            _smr_counts(annotated_b, label_b, sample_col_b),
            on=["Hugo_Symbol"],
            how="full",
            coalesce=True,
        )
        .join(_gene_counts(annotated_a, label_a, sample_col_a), on="Hugo_Symbol", how="left")
        .join(_gene_counts(annotated_b, label_b, sample_col_b), on="Hugo_Symbol", how="left")
        .with_columns(
            pl.col(f"n_smr_{label_a}").fill_null(0).cast(pl.Int64),
            pl.col(f"n_smr_{label_b}").fill_null(0).cast(pl.Int64),
            pl.col(f"n_gene_{label_a}").fill_null(0).cast(pl.Int64),
            pl.col(f"n_gene_{label_b}").fill_null(0).cast(pl.Int64),
        )
        .filter((pl.col(f"n_gene_{label_a}") > 0) & (pl.col(f"n_gene_{label_b}") > 0))
        .rename({"Hugo_Symbol": "gene"})
        .join(entries, on="gene", how="inner")
        .join(props.filter(pl.col("state") > 0), on="uniprot", how="semi")
        .select("uniprot", pl.exclude("uniprot"))
    )

    merged = merged.with_columns(
        (pl.col(f"n_smr_{label_a}") / pl.col(f"n_gene_{label_a}")).alias(f"rate_{label_a}"),
        (pl.col(f"n_smr_{label_b}") / pl.col(f"n_gene_{label_b}")).alias(f"rate_{label_b}"),
    )

    # Effect size as a fold change of SMR-hit rates, with pseudo counts
    eps = 1e-3
    merged = merged.with_columns(
        fold_change=((pl.col(f"rate_{label_a}") + eps) / (pl.col(f"rate_{label_b}") + eps))
    ).with_columns(log2fc=pl.col("fold_change").log(base=2))

    p_values = [
        _compare_fisher(
            row[f"n_smr_{label_a}"],
            row[f"n_gene_{label_a}"],
            row[f"n_smr_{label_b}"],
            row[f"n_gene_{label_b}"],
        )
        for row in merged.iter_rows(named=True)
    ]

    df = merged.with_columns(pl.Series("p_value", p_values, dtype=pl.Float64))
    fdr = multipletests(df["p_value"], method="fdr_bh")[1]
    df = df.with_columns(pl.Series("q_value", fdr))

    return CompareResult(frame=df.sort("p_value"))


def _drop_synonymous(annotated: pl.DataFrame) -> pl.DataFrame:
    """Drop protein-level synonymous mutations, which the background rate does not cover."""
    hgvsp_col = next(
        (c for c in ("HGVSp", "HGVSp_Short") if c in annotated.collect_schema().names()), None
    )

    if hgvsp_col is None:
        warn("No `HGVSp` or `HGVSp_Short` column; silent mutations might be counted.", stacklevel=4)
        return annotated

    aa = pl.col(hgvsp_col).str.extract_groups(r"^p\.\(?([A-Za-z*]+)\d+([A-Za-z*]+)\)?$")
    annotated = annotated.filter(
        pl.when(
            pl.col(hgvsp_col).str.contains("=|%3D") | (aa.struct.field("1") == aa.struct.field("2"))
        )
        .then(False)
        .otherwise(True)
    )

    return annotated


def _enrich_binomial(gene_mut: pl.DataFrame, p_exp: float) -> float:
    """One-sided binomial test for SMR enrichment given an expected share.

    Each gene mutation is one trial with success = "in SMR".
    Under H0, SMR count is binomial in `n_obs` with success probability
    `p_exp`. Rejecting H0 means the observed SMR share exceeds `p_exp`.

    Args:
        gene_mut: Annotated gene-level MAF (must contain `in_smr`).
        p_exp: Expected SMR share under H0, in [0, 1].

    Returns:
        float: One-sided binomial p-value (alternative: greater).
    """
    smr_maf = gene_mut.filter("in_smr")
    k_obs = smr_maf.height
    n_obs = gene_mut.height

    p_binom = stats.binomtest(k_obs, n_obs, p_exp, alternative="greater").pvalue
    return float(p_binom)


def _compare_fisher(n_smr_a: int, n_gene_a: int, n_smr_b: int, n_gene_b: int) -> float:
    """Two-sided cross-cohort Fisher's exact test.

    Tests whether the fraction of gene-mutated patients whose mutations fall
    in any of the gene's SMR regions differs between two cohorts.

    Args:
        n_smr_a: Patients in cohort a with >=1 mutation in any of the
            gene's SMR regions.
        n_gene_a: Patients in cohort a with >=1 mutation in this gene.
        n_smr_b: Patients in cohort b with >=1 mutation in any of the
            gene's SMR regions.
        n_gene_b: Patients in cohort b with >=1 mutation in this gene.

    Returns:
        Two-sided p-value from Fisher's exact test.
    """
    contingency_table = np.array([[n_smr_a, n_gene_a - n_smr_a], [n_smr_b, n_gene_b - n_smr_b]])
    p = cast(float, stats.fisher_exact(contingency_table, alternative="two-sided")[1])

    return p


def _fold_change(gene_mut: pl.DataFrame, gene_atlas_agg: pl.DataFrame) -> float:
    """Background-weighted observed-vs-expected fold change for the SMR.

    The cohort's SMR hit rate divided by the background-weighted SMR fraction.

    Args:
        gene_mut: Gene-level annotated MAF (must contain `in_smr`).
        gene_atlas_agg: Aggregated atlas DataFrame for the same gene.

    Returns:
        Fold change. `nan` if the gene has no mutation or no background
        signal; `inf` if SMR background is zero but mutations landed in SMRs.
    """
    n_obs = gene_mut.height
    if n_obs == 0:
        return float("nan")
    k_obs = gene_mut.filter("in_smr").height

    bg = gene_atlas_agg.select("in_smr", "background_rate")
    total_bg = float(bg["background_rate"].sum())
    if total_bg == 0:
        return float("nan")

    p_exp = float(bg.filter("in_smr")["background_rate"].sum()) / total_bg
    if p_exp == 0:
        return float("inf") if k_obs > 0 else float("nan")

    return (k_obs / n_obs) / p_exp
