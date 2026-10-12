"""InterPro API adapter."""

import json
from urllib.error import HTTPError
from urllib.request import urlopen

type Domain = tuple[str, str, int, int]  # accession, name, start, end

INTERPRO_API = "https://www.ebi.ac.uk/interpro/api"


def fetch_interpro(uniprot_id: str) -> list[Domain]:
    """Fetch curated InterPro domains.

    Args:
        uniprot_id: UniProt ID used to fetch InterPro domains.

    Returns:
        A list of `(accession, name, start, end)` in 1-based,
        inclusive protein coordinates. Empty list if no domain entries are found
        for the protein.
    """
    url_path = f"entry/interpro/protein/uniprot/{uniprot_id}"
    query = "type=domain&page_size=200"
    url = f"{INTERPRO_API}/{url_path}?{query}"

    try:
        with urlopen(url, timeout=30) as response:
            if response.status == 204:
                return []
            entries = json.loads(response.read())
    except HTTPError:
        raise ValueError(f"InterPro lookup failed for {uniprot_id!r}.") from None

    domains: list[Domain] = []
    for entry in entries.get("results", []):
        meta = entry.get("metadata", {})
        accession = meta.get("accession", "?")
        full_name = meta.get("name") or ""
        name = full_name.split(",", 1)[-1].strip()

        for protein in entry.get("proteins", []):
            for loc in protein.get("entry_protein_locations", []):
                for frag in loc.get("fragments", []):
                    domains.append((accession, name, int(frag["start"]), int(frag["end"])))

    return domains
