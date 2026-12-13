"""InterPro API adapter."""

import json
from functools import cache
from urllib.request import urlopen

from .helpers import retry, skip_on_error

type Domain = tuple[str, str, int, int]  # accession, name, start, end

INTERPRO_API = "https://www.ebi.ac.uk/interpro/api"


@skip_on_error
@cache
@retry()
def fetch_interpro(
    uniprot: str, short_name: bool = True, entry_type: str = "domain"
) -> list[Domain]:
    """Fetch curated InterPro domains.

    Args:
        uniprot: UniProt accession used to fetch InterPro domains.
        short_name: If True, name domains by their InterPro short name;
            Fall back to full name if not available.
        entry_type: InterPro entry type to fetch.

    Returns:
        A list of `(accession, name, start, end)` in 1-based,
        inclusive protein coordinates. Empty list if no domain entries are found
        for the protein; `None` if the request fails.
    """
    url_path = f"entry/interpro/protein/uniprot/{uniprot}"
    query = f"type={entry_type}&page_size=200&extra_fields=short_name"
    url = f"{INTERPRO_API}/{url_path}?{query}"

    with urlopen(url, timeout=30) as response:
        if response.status == 204:
            return []
        entries = json.loads(response.read())

    domains: list[Domain] = []
    for entry in entries.get("results", []):
        meta = entry.get("metadata", {})
        accession = meta.get("accession", "?")
        full = meta.get("name") or ""
        short = entry.get("extra_fields", {}).get("short_name")
        name = (short or full) if short_name else full

        for protein in entry.get("proteins", []):
            for loc in protein.get("entry_protein_locations", []):
                for frag in loc.get("fragments", []):
                    domains.append((accession, name, int(frag["start"]), int(frag["end"])))

    return domains
