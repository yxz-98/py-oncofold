"""Helper functions."""

from collections.abc import Iterable

import polars as pl


def _check_columns(ref: Iterable[str], frame: pl.LazyFrame | pl.DataFrame) -> bool:
    """Check if required columns are present in the frame."""
    missing = [r for r in ref if r not in frame.collect_schema().names()]
    if any(missing):
        raise ValueError(f"Required columns missing: {missing!r}")
    return True
