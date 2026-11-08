"""Loader interface."""

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import polars as pl
from polars._dependencies import pandas as pd
from validators import url as is_url

from ..core import Structure

UNIPROT_REGEX = re.compile(r"[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2}")
PDB_ID_REGEX = re.compile(r"[1-9][A-Z0-9]{3}|PDB_[A-Z0-9]{8}|0000[A-Z0-9]{4}", re.IGNORECASE)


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


@dataclass
class StructureLoader(Loader[StructureTIn, Structure]):
    """Load structure data from a file, URL, UniProt accession or PDB ID as a `Structure`.

    Loaders return a `Structure` that keeps the file content as is,
    with an atom table that follows `ATOMS_SCHEMA`; see `Structure`.

    UniProt accession (`UNIPROT_REGEX`) is checked against UniProt accession help page regex:
    https://www.uniprot.org/help/accession_numbers.

    PDB ID (`PDB_ID_REGEX`) follows the format described at:
    https://www.rcsb.org/docs/general-help/identifiers-in-pdb.

    Attributes:
        chain: Chain that holds the protein. Default is "A".
        uniprot: UniProt accession of the protein to plot.
            `plot.prot3d()` set this automatically to have `PDBeLoader` find the chain.
    """

    chain: str = "A"
    uniprot: str | None = None

    @staticmethod
    def _load_type(data: StructureTIn) -> Literal["file", "url", "uniprot", "pdb_id"]:
        """Determine the type of structure data to load."""
        if Path(data).resolve().is_file():
            return "file"
        elif is_url(data):
            return "url"
        elif isinstance(data, str):
            if UNIPROT_REGEX.fullmatch(str(data)):
                return "uniprot"
            if PDB_ID_REGEX.fullmatch(str(data)):
                return "pdb_id"

        raise ValueError(f"Invalid structure data: {data}")
