"""AlphaFold API adapter."""

import json
from dataclasses import dataclass
from typing import Literal
from urllib.request import urlopen

from ..core import Structure
from ..services.loaders import StructureTIn
from .helpers import retry
from .pdb import PDBLoader
from .structure import parse_structure

ALPHAFOLD_API = "https://alphafold.ebi.ac.uk/api/prediction"

type AlphaFoldFmt = Literal["pdb", "mmcif"]


@retry()
def load_alphafold(uniprot: str, fmt: AlphaFoldFmt = "pdb") -> str:
    """Load canonical AlphaFold PDB or PDBx/mmCIF file of a protein.

    Args:
        uniprot: UniProt accession of the canonical AlphaFold entry.
        fmt: Format of the file to load. Default "pdb".

    Returns:
        The PDB or PDBx/mmCIF file content from AlphaFold.
    """
    with urlopen(f"{ALPHAFOLD_API}/{uniprot}", timeout=30) as response:
        entries = json.loads(response.read() or "[]")  # Empty response

    canonical = next((e for e in entries if e["uniprotAccession"] == uniprot), None)
    if canonical is None:
        raise ValueError(f"No canonical AlphaFold entry for {uniprot!r}.")

    match fmt:
        case "pdb":
            url = canonical["pdbUrl"]
        case "mmcif":
            url = canonical["cifUrl"]
        case _:
            raise ValueError(f"Invalid format: {fmt}.")

    with urlopen(url, timeout=60) as response:
        return response.read().decode()


@dataclass
class AlphaFoldLoader(PDBLoader):
    """Load an AlphaFold structure file from a UniProt accession.

    Fall back to PDBLoader if not a UniProt accession.

    Attributes:
        chain: Chain that holds the protein. Default is "A".
        fmt: Format of the file to load from AlphaFold. Default "pdb".
    """

    fmt: AlphaFoldFmt = "pdb"

    def __call__(self, data: StructureTIn) -> Structure:
        """Load an AlphaFold structure file from a UniProt accession."""
        if self._load_type(data) != "uniprot":
            return PDBLoader.__call__(self, data)

        text = load_alphafold(str(data), self.fmt)

        return Structure(text, self.chain, parse_structure(text, self.fmt, data), fmt=self.fmt)
