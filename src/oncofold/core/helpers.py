"""Helper functions."""

from collections.abc import Iterable, Mapping

import polars as pl


def _check_columns(ref: Iterable[str], frame: pl.LazyFrame | pl.DataFrame) -> bool:
    """Check if required columns are present in the frame."""
    if missing := [r for r in ref if r not in frame.collect_schema().names()]:
        raise ValueError(f"Required columns missing: {missing!r}")

    if isinstance(ref, Mapping) and (
        wrong := [
            f"{c}: {frame.collect_schema()[c]}, not {t}"
            for c, t in ref.items()
            if frame.collect_schema()[c] != t
        ]
    ):
        raise ValueError(f"Wrong column types: {wrong!r}")

    return True
