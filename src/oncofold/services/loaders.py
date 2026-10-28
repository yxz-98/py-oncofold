"""Loader interface."""

import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal

import polars as pl
from polars._dependencies import pandas as pd
from validators import url as is_url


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


StructureTIn = str | Path


class StructureLoader(Loader[StructureTIn, str]):
    """Load structure data from a file, URL or UniProt accession as PDB-format text.

    Loaders of other formats are expected to convert and return PDB-format text.

    UniProt accession is checked against UniProt accession help page regex:
    https://www.uniprot.org/help/accession_numbers.
    """

    @staticmethod
    def _load_type(data: StructureTIn) -> Literal["file", "url", "uniprot"]:
        """Determine the type of structure data to load."""
        if Path(data).resolve().is_file():
            return "file"
        elif is_url(data):
            return "url"
        elif isinstance(data, str):
            ACCESSION = re.compile(
                r"[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2}"
            )
            if ACCESSION.fullmatch(str(data)):
                return "uniprot"

        raise ValueError(f"Invalid structure data: {data}")
