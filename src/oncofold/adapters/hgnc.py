"""HGNC API adapter."""

import json
from urllib.request import Request, urlopen

from .helpers import retry, skip_on_error

HGNC_API = "https://rest.genenames.org/fetch/symbol"


@skip_on_error
@retry()
def fetch_uniprot_accession(gene: str) -> str | None:
    """Fetch UniProt accession of a given gene.

    Keep the first entry's UniProt accession if multiple are found.

    Args:
        gene: Gene symbol.

    Returns:
        UniProt accession; `None` if HGNC has no entry or request fails.
    """
    url = f"{HGNC_API}/{gene}"
    request = Request(url, headers={"Accept": "application/json"})

    with urlopen(request, timeout=30) as response:
        entries = json.loads(response.read())

    docs = entries.get("response", {}).get("docs", [])
    uniprot_accessions = docs[0].get("uniprot_ids") if docs else None

    return uniprot_accessions[0] if uniprot_accessions else None
