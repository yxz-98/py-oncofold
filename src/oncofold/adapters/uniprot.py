"""UniProt API adapter."""

import json
from functools import cache
from urllib.request import urlopen

from .helpers import retry, skip_on_error

UNIPROT_API = "https://rest.uniprot.org/uniprotkb"


@skip_on_error
@retry()
def fetch_protein_length(uniprot: str) -> int | None:
    """Fetch canonical sequence length of `uniprot`.

    Args:
        uniprot: UniProt ID.

    Returns:
        Protein sequence length; `None` if UniProt has no such entry or request fails.
    """
    with urlopen(f"{UNIPROT_API}/{uniprot}.json?fields=length", timeout=30) as response:
        return json.load(response).get("sequence", {}).get("length")


@skip_on_error
@cache
@retry()
def fetch_protein_sequence(uniprot: str) -> str | None:
    """Fetch canonical sequence of `uniprot`.

    Args:
        uniprot: UniProt ID.

    Returns:
        Protein sequence in one-letter codes; `None` if UniProt has no such entry or request fails.
    """
    with urlopen(f"{UNIPROT_API}/{uniprot}.json?fields=sequence", timeout=30) as response:
        return json.load(response).get("sequence", {}).get("value")


@skip_on_error
@retry()
def fetch_gene_name(uniprot: str) -> str | None:
    """Fetch gene name of a given UniProt ID.

    Keep the first entry's gene name if multiple are found.

    Args:
        uniprot: UniProt ID.

    Returns:
        Gene name; `None` if UniProt has no entry or request fails.
    """
    with urlopen(f"{UNIPROT_API}/{uniprot}.json?fields=gene_names", timeout=30) as response:
        genes = json.load(response).get("genes", [])

    return genes[0].get("geneName", {}).get("value") if genes else None
