"""PDBe API adapter."""

import json
from dataclasses import dataclass
from typing import Literal
from urllib.request import urlopen
from warnings import warn

from ..core import Structure
from ..services.loaders import StructureTIn
from .helpers import retry, skip_on_error
from .mmcif import MMCIFLoader
from .structure import parse_structure

PDBE_DOWNLOAD_API = "https://www.ebi.ac.uk/pdbe/entry-files/download"
PDBE_MAPPINGS_API = "https://www.ebi.ac.uk/pdbe/api/mappings"
PDBE_BEST_STRUCTURES_API = f"{PDBE_MAPPINGS_API}/best_structures"
PDBE_UNIPROT_CHAIN_API = f"{PDBE_MAPPINGS_API}/uniprot"


type PDBeFmt = Literal["pdb", "mmcif"]


@retry()
def load_pdbe(entry: str, fmt: PDBeFmt = "mmcif") -> str:
    """Load PDB or PDBx/mmCIF file from PDBe of a protein.

    Note:
        Future notes on the new wwPDB PDB ID format:
            Only new 12-character IDs will be issued after July 20, 2027, according to wwPDB:
            https://www.wwpdb.org/documentation/new-format-for-pdb-ids.
            Previous 4-character PDB IDs will be accessed via "pdb_0000" prefix.
            The legacy PDB-formatted files will not be available for new entries.

    Args:
        entry: 4-character PDB ID, or extended PDB ID with or without the `pdb_` prefix.
            OncoFold supports both the legacy and new PDB ID formats.
        fmt: Format of the file to load. Default "mmcif".

    Returns:
        The PDB or PDBx/mmCIF file content from PDBe.
    """
    entry = _extended_pdb_id(entry)
    match fmt:
        case "pdb":
            if not entry.startswith("pdb_0000"):
                raise ValueError(f"No PDB-format file for {entry!r}.")
            url = f"{PDBE_DOWNLOAD_API}/pdb{entry[8:]}.ent"
        case "mmcif":
            url = f"{PDBE_DOWNLOAD_API}/{entry.removeprefix('pdb_0000')}.cif"
        case _:
            raise ValueError(f"Invalid format: {fmt}.")

    with urlopen(url, timeout=60) as response:
        return response.read().decode()


@skip_on_error
@retry()
def fetch_best_structure_id_chain(uniprot: str) -> tuple[str, str] | None:
    """Fetch the PDB ID and chain of the best structure for a UniProt accession."""
    with urlopen(f"{PDBE_BEST_STRUCTURES_API}/{uniprot}", timeout=30) as response:
        rows = json.load(response)[uniprot]

    return next(((row["pdb_id"], row["chain_id"]) for row in rows), None)


@skip_on_error
@retry()
def fetch_uniprot_chain(pdb_id: str, uniprot: str | None) -> str | None:
    """Fetch the chain of a given UniProt accession from PDBe."""
    if uniprot is None:
        return None

    pdb_id = _extended_pdb_id(pdb_id)
    with urlopen(f"{PDBE_UNIPROT_CHAIN_API}/{pdb_id}", timeout=30) as response:
        accessions = json.load(response)[pdb_id]["UniProt"]

    return next((m["chain_id"] for m in accessions.get(uniprot, {}).get("mappings", [])), None)


def _extended_pdb_id(pdb_id: str) -> str:
    """Return full extended PDB ID."""
    return f"pdb_{pdb_id.lower().removeprefix('pdb_').zfill(8)}"


@dataclass
class PDBeLoader(MMCIFLoader):
    """Load an experimental structure file from PDBe.

    For a UniProt accession, load PDBe's best structure and the chain that
    holds the protein. For a PDB ID, find the chain of `uniprot` from PDBe;
    use `chain` if `uniprot` is not set or the lookup fails.

    Recommended to provide the PDB ID for a stable choice as
    ranking of best structures can change.

    Fall back to `MMCIFLoader` if not a PDB ID or UniProt accession.

    Attributes:
        chain: Chain that holds the protein. Default is "A".
        fmt: Format of the file to load from PDBe. Default "mmcif".
    """

    fmt: PDBeFmt = "mmcif"

    def __call__(self, data: StructureTIn) -> Structure:
        """Load a structure from PDBe by PDB ID or UniProt accession, or from a file or URL."""
        match self._load_type(data):
            case "uniprot":
                best = fetch_best_structure_id_chain(str(data))
                if best is None:
                    raise ValueError(f"PDBe has no PDB entries for {data!r}, or the lookup failed.")
                entry, chain = best
            case "pdb_id":
                entry = str(data)
                if not (chain := fetch_uniprot_chain(entry, self.uniprot)):
                    warn(
                        f"Unable to determine the chain for {data!r}; fall back to {self.chain!r}.",
                        stacklevel=2,
                    )
                    chain = self.chain
            case _:  # Structure file or URL
                return MMCIFLoader.__call__(self, data)

        text = load_pdbe(entry, self.fmt)

        return Structure(text, chain, parse_structure(text, self.fmt, data), fmt=self.fmt)
