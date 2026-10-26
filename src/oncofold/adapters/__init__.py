"""OncoFold file and web service adapters."""

from .alphafold import load_alphafold
from .atlas import AtlasLoader, cache_atlas, load_atlas
from .chimerax import render_structure as render_chimerax
from .chimerax import send_cmds as send_chimerax_cmds
from .hgnc import fetch_uniprot_accession
from .interpro import fetch_interpro
from .maf import MAFLoader
from .pdb import PDBLoader, check_pdb, load_pdb
from .uniprot import fetch_gene_name, fetch_protein_length

__all__ = [
    "AtlasLoader",
    "MAFLoader",
    "PDBLoader",
    "cache_atlas",
    "check_pdb",
    "fetch_gene_name",
    "fetch_interpro",
    "fetch_protein_length",
    "fetch_uniprot_accession",
    "load_alphafold",
    "load_atlas",
    "load_pdb",
    "render_chimerax",
    "send_chimerax_cmds",
]
