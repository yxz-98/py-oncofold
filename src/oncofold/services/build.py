"""OncoFold services to build core objects."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path

import polars as pl
from polars._dependencies import pandas as pd

from ..core import Mutation


class MutationLoader(ABC):
    """Interface for adapters that load mutations from one file or frame.

    Attributes:
        data: The data to load the mutations from.

    Methods:
        __init__: Initialize mutation loader with additional arguments if any.
        __call__: Load mutation from data.
    """

    @abstractmethod
    def __call__(
        self, data: str | Path | pl.LazyFrame | pl.DataFrame | pd.DataFrame
    ) -> pl.LazyFrame:
        """Load the mutation from the file."""
        ...


def build_mutation(
    loader: MutationLoader,
    data: str | Path | pl.LazyFrame | pl.DataFrame | pd.DataFrame,
    label: str | None = None,
    genes: str | Sequence[str] | None = None,
) -> Mutation:
    """Build `Mutation` object with the specified adapter.

    Args:
        loader: The loader to use to build the `Mutation` object.
        data: The data to load from.
        label: The label to assign to the `Mutation` object as cohort name.
        genes: The genes to filter the `Mutation` object by Hugo symbol.

    Returns:
        A `Mutation` object.
    """
    frame = loader(data)

    if genes is not None:
        genes = [genes] if isinstance(genes, str) else genes
        frame = frame.filter(pl.col("Hugo_Symbol").is_in(genes))

    if label is None and isinstance(data, (str, Path)):
        label = Path(data).stem

    return Mutation(frame, label=label)
