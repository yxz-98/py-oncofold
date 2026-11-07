"""PDB file adapter."""

from pathlib import Path
from urllib.request import urlopen

from validators import url as is_url

from ..core import Structure
from ..services.loaders import StructureLoader, StructureTIn
from .helpers import retry

# PDB column slices of ATOM/HETATM records
PDB_RECORD = slice(0, 6)
PDB_ATOM_NAME = slice(12, 16)
PDB_RES_NAME = slice(17, 20)
PDB_CHAIN = slice(21, 22)
PDB_RES_NUM = slice(22, 26)
PDB_X, PDB_Y, PDB_Z = slice(30, 38), slice(38, 46), slice(46, 54)
PDB_BFACTOR = slice(60, 66)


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


def check_pdb(pdb_text: str, pdb_path: Path | str) -> None:
    """Check if a PDB file is valid.

    Args:
        pdb_text: The PDB file content.
        pdb_path: The path or URL to the PDB file; only used for error messages.
    """
    atoms = [line for line in pdb_text.splitlines() if line.startswith("ATOM")]
    if not atoms or any(len(line) < PDB_BFACTOR.stop for line in atoms):
        raise ValueError(f"Missing or shorter than 66 characters ATOM records in {pdb_path}.")
    try:
        for line in atoms:
            _ = int(line[PDB_RES_NUM]), float(line[PDB_X]), float(line[PDB_Y]), float(line[PDB_Z])
    except ValueError:
        raise ValueError(f"{pdb_path} has bad residue numbers or coordinates.") from None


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

        check_pdb(pdb_text, data)
        return Structure(pdb_text, self.chain)
