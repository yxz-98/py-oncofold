"""PDB file adapter."""

import io
from pathlib import Path
from typing import cast
from urllib.request import urlopen

import polars as pl
from Bio.PDB.PDBParser import PDBParser
from Bio.PDB.Structure import Structure as BioStructure
from validators import url as is_url

from ..core import Structure
from ..services.loaders import StructureLoader, StructureTIn
from .helpers import _atom_table, retry


@retry()
def fetch_pdb(pdb: str) -> str:
    """Fetch a PDB file from a URL.

    Args:
        pdb: URL to PDB file. The URL must be a valid PDB file URL.

    Returns:
        PDB file content.
    """
    if not is_url(pdb):
        raise ValueError(f"Invalid PDB URL: {pdb}.")

    with urlopen(pdb, timeout=60) as resp:
        pdb_text = resp.read().decode("utf-8")

    return pdb_text


def load_pdb(pdb: Path | str) -> str:
    """Load one PDB file.

    Args:
        pdb: Path to PDB file.

    Returns:
        PDB file content.
    """
    if isinstance(pdb, str):
        pdb = Path(pdb).resolve()
    if not pdb.is_file():
        raise FileNotFoundError(f"PDB file not found: {pdb}.")

    pdb_text = pdb.read_text()

    return pdb_text


def parse_pdb(pdb_text: str, id: Path | str) -> pl.DataFrame:
    """Parse a PDB file into the atom table.

    Args:
        pdb_text: The PDB file content.
        id: The ID for the structure; see `PDBParser.get_structure`.

    Returns:
        pl.DataFrame: The atom table; see `Structure.atoms`.
    """
    parser = PDBParser(QUIET=True)
    atoms = _atom_table(cast(BioStructure, parser.get_structure(str(id), io.StringIO(pdb_text))))
    if not (atoms["record"] == "ATOM").any():
        raise ValueError(f"No ATOM records in {id}.")

    return atoms


class PDBLoader(StructureLoader):
    """Load structure data from a PDB file or URL.

    The URL must be a valid PDB file URL.

    Attributes:
        chain: Chain that holds the protein. Default is "A".
    """

    def __call__(self, data: StructureTIn) -> Structure:
        """Load structure data from a PDB file or URL."""
        match self._load_type(data):
            case "file":
                pdb_text = load_pdb(data)
            case "url":
                pdb_text = fetch_pdb(str(data))
            case _:
                raise ValueError(f"{type(self).__name__} cannot load {data!r}.") from None

        return Structure(pdb_text, self.chain, parse_pdb(pdb_text, data))
