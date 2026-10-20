"""Volcano plot for enrich or compare results."""

from collections.abc import Sequence
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from adjustText import adjust_text
from matplotlib.axes import Axes

from ...core import Result


def volcano(
    result: Result,
    y: Literal["fdr_over_bg", "fdr_over_rest", "q_value"] | None = None,
    y_threshold: float = 0.05,
    x: Literal["log2fc", "fold_change"] = "log2fc",
    x_threshold: float = 1.0,
    n: int = 10,
    label_by: Literal["gene", "uniprot"] = "gene",
    highlights: Sequence[str] | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Volcano plot for enrich or compare results.

    Args:
        result: `enrich` or `compare` result. Required columns:

            | Label: default `gene`; override with `label_by`
            | Log2 fold change: default `log2fc`; override with `x`
            | Significance: default auto-detect from `fdr_over_bg`, `fdr_over_rest`, or `q_value`;
                override with `y`

        y: Significance column name.
        y_threshold: Significance threshold and horizontal reference line.
        x: Log2 fold change column name (default `log2fc`).
        x_threshold: `|log2fc|` threshold and vertical reference lines.
        n: Number of top-ranked genes to label with names.
        highlights: Labels to highlight in the plot. This must be values in `label_by`.
        label_by: Column to use for labels.
        ax: Existing Axes; if None, creates a 7x6 figure.

    Returns:
        Axes: The Axes with the plot drawn.
    """
    if label_by not in result.frame.columns:
        raise ValueError(f"Column {label_by!r} not found in `result.frame`.")
    if x not in result.frame.columns:
        raise ValueError(f"Column {x!r} not found in `result.frame`.")
    if y is not None and y not in result.frame.columns:
        raise ValueError(f"Column {y!r} not found in `result.frame`.")
    y = y or next(
        (
            c
            for c in ("fdr_over_bg", "fdr_over_rest", "q_value")
            if c in result.frame.columns and result.frame[c].null_count() < result.frame.height
        ),
        None,
    )
    if y is None:
        raise ValueError("No significance column found in `result.frame`.")

    df = (
        result.frame.select(
            label=pl.col(label_by),
            x=pl.col(x),
            y=pl.col(y).clip(lower_bound=1e-300).log(base=10).mul(-1),
            raw_y=pl.col(y),
        )
        .drop_nulls()
        .filter(pl.col("x").is_finite() & pl.col("y").is_finite())
        .with_columns(
            rank=(pl.col("x") * pl.col("y")).abs(),
            sig=(pl.col("raw_y") < y_threshold),
        )
        .with_columns(
            up=(pl.col("sig") & (pl.col("x") > x_threshold)),
            down=(pl.col("sig") & (pl.col("x") < -x_threshold)),
        )
        .with_columns(
            ns=(~pl.col("up") & ~pl.col("down")),
        )
        .sort("rank", descending=True)
    )
    if df.is_empty():
        raise ValueError("No data to plot.")
    up, down, ns = df.filter("up"), df.filter("down"), df.filter("ns")

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))

    ax.scatter(ns["x"], ns["y"], s=14, color="#eeeeee", alpha=0.6, edgecolor="none")
    ax.scatter(up["x"], up["y"], s=34, color="#da1212", alpha=0.9, edgecolor="none")
    ax.scatter(down["x"], down["y"], s=34, color="#11468f", alpha=0.9, edgecolor="none")

    axline_kwargs = {"color": "#888888", "linestyle": "--", "linewidth": 0.7, "alpha": 0.7}
    ax.axhline(-np.log10(y_threshold), **axline_kwargs)
    ax.axvline(x_threshold, **axline_kwargs)
    ax.axvline(-x_threshold, **axline_kwargs)
    ax.axvline(0, **axline_kwargs)

    highlight_set = set(highlights) if highlights else set()
    labels = []
    for row in df.head(n).iter_rows(named=True):
        if row["label"] in highlight_set:
            continue
        labels.append(ax.text(row["x"], row["y"], row["label"], fontsize=8, color="#333333"))

    highlight_labels = []
    if highlights:
        hl_df = df.filter(pl.col("label").is_in(list(highlights)))
        if not hl_df.is_empty():
            ax.scatter(
                hl_df["x"].to_numpy(),
                hl_df["y"].to_numpy(),
                s=90,
                facecolor="#ffd400",
                edgecolor="none",
                linewidth=1.2,
                zorder=10,
            )

            for row in hl_df.iter_rows(named=True):
                highlight_labels.append(
                    ax.text(
                        row["x"],
                        row["y"],
                        row["label"],
                        fontsize=10,
                        fontweight="bold",
                        zorder=11,
                    )
                )

    adjust_text(
        labels + highlight_labels,
        ax=ax,
        expand=(1.2, 1.2),
        max_move=None,
        arrowprops=dict(arrowstyle="-", color="#aaaaaa", lw=0.5),
    )

    x_label = x.replace("_", " ").title()
    y_label = (
        rf"$-\log_{{10}}$({y.replace('value', '').replace('_', ' ').title().replace('Fdr', 'FDR')})"
    )
    ax.set_xlabel(x_label, fontsize=11)
    ax.set_ylabel(y_label, fontsize=11)

    ax.spines[["top", "right"]].set_visible(False)

    return ax
