"""OncoFold file and web service adapters."""

from .alphafold import AlphaFoldLoader
from .atlas import AtlasLoader, cache_atlas
from .chimerax import render_structure as render_chimerax
from .chimerax import send_cmds as send_chimerax_cmds
from .hgnc import fetch_uniprot_accession
from .interpro import fetch_interpro
from .maf import MAFLoader
from .mmcif import MMCIFLoader
from .pdb import PDBLoader
from .pdbe import PDBeLoader
from .structure import load_structure, parse_structure
from .uniprot import fetch_gene_name, fetch_protein_length, fetch_protein_sequence

__all__ = [
    "AlphaFoldLoader",
    "AtlasLoader",
    "MAFLoader",
    "MMCIFLoader",
    "PDBLoader",
    "PDBeLoader",
    "cache_atlas",
    "fetch_gene_name",
    "fetch_interpro",
    "fetch_protein_length",
    "fetch_protein_sequence",
    "fetch_uniprot_accession",
    "load_structure",
    "parse_structure",
    "render_chimerax",
    "send_chimerax_cmds",
]
