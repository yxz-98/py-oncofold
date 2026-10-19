"""Loader interface."""

from abc import ABC, abstractmethod
from pathlib import Path

import polars as pl
from polars._dependencies import pandas as pd


class Loader[TIn, TOut](ABC):
    """Interface for adapters that load data from one file or frame.

    Methods:
        __init__: Initialize loader with additional arguments if any.
        __call__: Load data from the file.
    """

    @abstractmethod
    def __call__(self, data: TIn) -> TOut:
        """Load data from the file."""
        ...


MutationTIn = str | Path | pl.LazyFrame | pl.DataFrame | pd.DataFrame


class MutationLoader(Loader[MutationTIn, pl.LazyFrame]):
    """Load mutation data."""

    ...


ReferenceTIn = str | Path | pl.LazyFrame | pl.DataFrame | pd.DataFrame | None
ReferenceTOut = tuple[pl.LazyFrame, pl.LazyFrame | None, pl.LazyFrame | None]


class ReferenceLoader(Loader[ReferenceTIn, ReferenceTOut]):
    """Load reference data.

    Loaders are expected to return a tuple of 3 elements:
    entries, coords, props.

    Note: structs are not returned by the loader.
    """

    ...
