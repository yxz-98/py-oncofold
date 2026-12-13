"""Draw plots into one multi-panel figure with mosaic layout."""

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.typing import HashableList


def multipanel(
    layout: str | list[HashableList[str]],
    plots: Mapping[str, Callable[..., Any]],
    width_ratios: Sequence[float] | None = None,
    height_ratios: Sequence[float] | None = None,
    wspace: float | None = None,
    hspace: float | None = None,
    figsize: tuple[float, float] | None = None,
    show_labels: bool = False,
) -> Figure:
    """Draw plots into one multi-panel figure with mosaic layout.

    Note:
        The grid is fixed before any plot is drawn, so OncoFold plots that size
        their content from their Axes, such as `lollipop` and `prot3d(mode="cloud")`, stay correct.
        Legends for those plots are drawn outside a grid cell. Use `wspace` or `hspace`
        to leave room for them; a legend in the last column needs a wider `figsize`.

    Args:
        layout: Grid cells, as one of:

            | str: One-character cell labels, rows separated by ";", and "." for an empty cell.
                e.g. "AB;CC"
            | list[list[str]]: Nested lists of cell labels, e.g. [["A", "B"], ["C", "C"]].

        plots: What to draw into each grid cell, keyed by cell label in `layout`.
            Each value is a callable that `multipanel` calls with `ax` as keyword argument alone
            that draws into that Axes. Bind other arguments first with `functools.partial`.
            All OncoFold plots already accept `ax`.
        width_ratios: Relative column widths as in `matplotlib.pyplot.subplot_mosaic`.
        height_ratios: Relative row heights as in `matplotlib.pyplot.subplot_mosaic`.
        wspace: Horizontal space between grid cells, as a fraction of the mean cell width.
        hspace: Vertical space between grid cells, as a fraction of the mean cell height.
        figsize: Figure size in inches; uses `matplotlib` default if `None`.
        show_labels: If `True`, anchored to each grid cell at the top-left corner.
            For example, "AB;CC" labels grids with A, B and C.

    Returns:
        Figure: The figure with every plot drawn.
    """
    fig, axd = plt.subplot_mosaic(
        layout,
        width_ratios=width_ratios,
        height_ratios=height_ratios,
        gridspec_kw={"wspace": wspace, "hspace": hspace},
        figsize=figsize,
    )
    if set(plots) != set(axd):
        plt.close(fig)
        raise ValueError(f"`plots` keys {sorted(plots)} must match `layout` cells {sorted(axd)}.")

    for label, ax in axd.items():
        plots[label](ax=ax)
        if show_labels:
            if (spec := ax.get_subplotspec()) is None:
                continue
            cell = spec.get_position(fig)
            ax.annotate(
                label,
                xy=(cell.x0, cell.y1),
                xycoords=fig.transFigure,
                xytext=(-8, 8),
                textcoords="offset points",
                fontsize=14,
                fontweight="bold",
                ha="right",
                va="baseline",
            )

    return fig
