"""Bar plot of significant or top-N genes from enrich or compare results."""

from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.colors import Normalize

from ..core import Result
from .helpers import SigColType, _default_sig_col, _neg_log10_label, _sig_col_name


def barplot(
    result: Result,
    sig_by: SigColType | None = None,
    threshold: float = 0.05,
    n: int | None = None,
    label_by: Literal["gene", "uniprot"] = "gene",
    direction: Literal["horizontal", "vertical"] = "horizontal",
    palette: str = "flare",
    ax: Axes | None = None,
) -> Axes:
    """Bar plot of genes with color gradient for enrich or compare results.

    Args:
        result: `enrich` or `compare` result. Required columns:

            | Label: default `gene`; override with `label_by`
            | Significance: default auto-detect from `fdr_over_bg`, `fdr_over_rest`, or `q_value`;
                override with `sig_by`

        sig_by: Significance column to rank, filter, and plot.
        threshold: Cutoff for `sig_by` excluding the value itself for filtering and plotting.
        n: Number of genes to plot. When set, `threshold` filtering is ignored.
        label_by: Column name to use for labels.
        direction: Bar direction. "horizontal" or "vertical".
        palette: Color palette for bars accepted by `seaborn.color_palette`.
        ax: Existing Axes; if None, creates a figure sized to the number of genes.

    Returns:
        Axes: The Axes with the plot drawn.
    """
    if label_by not in result.frame.columns:
        raise ValueError(f"Column {label_by!r} not found in `result.frame`.")
    if sig_by is not None and sig_by not in result.frame.columns:
        raise ValueError(f"Column {sig_by!r} not found in `result.frame`.")
    sig_by = sig_by or _default_sig_col(result)

    select = (
        result.top(n, by=sig_by)
        if n is not None
        else result.frame.filter(pl.col(sig_by) < threshold)
    )[label_by].to_list()
    df = (
        result.frame.filter(pl.col(label_by).is_in(select))
        .drop_nulls(sig_by)
        .sort(sig_by)
        .reverse()
    )

    if df.is_empty():
        raise ValueError("No data to plot.")

    if ax is None:
        fig_size = (
            (7, max(1.5, df.height * 0.45))
            if direction == "horizontal"
            else (max(3.5, df.height * 0.45), 7)
        )
        _, ax = plt.subplots(figsize=fig_size)

    axis_pos = np.arange(df.height)
    axis_val = -np.log10(df[sig_by].clip(lower_bound=1e-300).to_numpy())

    bar_cmap = sns.color_palette(palette, as_cmap=True)
    colors = bar_cmap(
        Normalize(vmin=0, vmax=max(axis_val.max(), -np.log10(threshold) * 1.5))(axis_val)
    )

    bar_dict = {"color": colors, "edgecolor": "white", "linewidth": 0.5}
    axline_dict = {
        "color": "#888888",
        "linestyle": "--",
        "linewidth": 0.7,
        "alpha": 0.8,
        "zorder": 0,
    }
    scale_dict = {"value": "function", "functions": (np.sqrt, np.square)}
    axis_label = _neg_log10_label(sig_by)

    if direction == "horizontal":
        ax.barh(axis_pos, axis_val, height=0.75, **bar_dict)
        ax.axvline(-np.log10(threshold), **axline_dict)
        ax.set_yticks(axis_pos)
        ax.set_yticklabels(df[label_by].to_list(), fontsize=10)
        ax.set_xlabel(axis_label, fontsize=11)
        if axis_val.max() > 5:
            ax.set_xscale(**scale_dict)
    else:  # Vertical
        ax.bar(axis_pos, axis_val, width=0.75, **bar_dict)
        ax.axhline(-np.log10(threshold), **axline_dict)
        ax.set_xticks(axis_pos)
        ax.set_xticklabels(df[label_by].to_list(), fontsize=10, rotation=45, ha="right")
        ax.set_ylabel(axis_label, fontsize=11)
        if axis_val.max() > 5:
            ax.set_yscale(**scale_dict)

    if n is not None:
        title = f"Top {df.height} genes by {_sig_col_name(sig_by)}"
    else:
        title = f"{df.height} significant genes ({_sig_col_name(sig_by)} < {threshold})"

    ax.set_title(title, fontsize=12, pad=8)

    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y" if direction == "horizontal" else "x", length=0)

    return ax
