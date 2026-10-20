"""Helpers functions for visualizations."""

from typing import Literal

from ...core import Result

type SigColType = Literal["fdr_over_bg", "fdr_over_rest", "q_value"]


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


def _sig_col_name(col: SigColType) -> str:
    """Convert to readable name for a significance column."""
    return col.replace("_", " ").title().replace("Fdr", "FDR").replace("Q Value", "q-value")


def _neg_log10_label(col: SigColType) -> str:
    """Axis label for a `-log10` significance column."""
    return rf"$-\log_{{10}}$({_sig_col_name(col)})"
