"""AlphaFold API adapter."""

import json
from urllib.error import HTTPError
from urllib.request import urlopen

from .helpers import retry

ALPHAFOLD_API = "https://alphafold.ebi.ac.uk/api/prediction"


@retry()
def load_alphafold(uniprot: str) -> str:
    """Load the canonical AlphaFold PDB of one protein.

    Args:
        uniprot: UniProt accession of the canonical AlphaFold entry.

    Returns:
        The PDB file content from AlphaFold.
    """
    url = f"{ALPHAFOLD_API}/{uniprot}"

    try:
        with urlopen(url, timeout=30) as response:
            if response.status == 204:
                raise ValueError(f"No canonical AlphaFold entry for {uniprot!r}.")
            entries = json.loads(response.read())
    except HTTPError:
        raise ValueError(f"AlphaFold lookup failed for {uniprot!r}.") from None

    canonical = next((e for e in entries if e["uniprotAccession"] == uniprot), None)
    if canonical is None:
        raise ValueError(f"No canonical AlphaFold entry for {uniprot!r}.")

    with urlopen(canonical["pdbUrl"], timeout=60) as response:
        return response.read().decode()
