"""Structure file adapters."""

import io
from pathlib import Path
from typing import Literal, cast
from urllib.request import urlopen

import polars as pl
from Bio.PDB.MMCIFParser import MMCIFParser
from Bio.PDB.PDBParser import PDBParser
from Bio.PDB.Polypeptide import PPBuilder
from Bio.PDB.Structure import Structure as BioStructure
from validators import url as is_url

from ..core.schemas import ATOMS_SCHEMA
from .helpers import retry


def load_structure(input: Path | str) -> str:
    """Load a structure file from a URL or file.

    Args:
        input: The URL or file path to the structure file.

    Returns:
        The structure file content.
    """
    match input:
        case Path():
            input = input.resolve()
            text = input.read_text()
        case str() if is_url(input):

            @retry()
            def fetch(url: str) -> str:
                with urlopen(url, timeout=60) as resp:
                    return resp.read().decode("utf-8")

            text = fetch(input)
        case str():
            input = Path(input).resolve()
            if not input.is_file():
                raise FileNotFoundError(f"Structure file not found: {input}.")
            text = input.read_text()
        case _:
            raise ValueError(f"Invalid structure input: {input!r}.")

    return text


def parse_structure(text: str, fmt: Literal["pdb", "mmcif"], id: Path | str) -> pl.DataFrame:
    """Parse a PDB or PDBx/mmCIF file into the atom table.

    Args:
        text: The PDB or PDBx/mmCIF file content.
        fmt: The format of `text`.
        id: The ID for the structure; see `PDBParser.get_structure` and `MMCIFParser.get_structure`.

    Returns:
        pl.DataFrame: The atom table; see `Structure.atoms`.
    """
    match fmt:
        case "pdb":
            parser = PDBParser(QUIET=True)
        case "mmcif":
            parser = MMCIFParser(QUIET=True)
        case _:
            raise ValueError(f"Invalid format: {fmt}.")

    atoms = _atom_table(cast(BioStructure, parser.get_structure(str(id), io.StringIO(text))))
    if not (atoms["record"] == "ATOM").any():
        raise ValueError(f"No ATOM records in {id} when parsed as {fmt}.")

    return atoms


def _atom_table(structure: BioStructure) -> pl.DataFrame:
    """Build the atom table for the first model of a Biopython structure.

    See `Structure.atoms`.
    """
    model = next(iter(structure), [])
    rows = [
        (
            "ATOM" if residue.id[0] == " " else "HETATM",
            atom.get_name(),
            residue.get_resname(),
            chain.id,
            residue.id[1],
            *(float(str(v)) for v in atom.coord),  # Ensure rounding as in the structure file
            (chain.id, residue.id),
        )
        for chain in model
        for residue in chain
        for atom in residue
    ]

    # Identify residues within a peptide
    peptides = PPBuilder().build_peptides(model, aa_only=False) if rows else []
    in_peptides = {(r.get_parent().id, r.id) for peptide in peptides for r in peptide}
    rows = [(*row, residue in in_peptides) for *row, residue in rows]

    return pl.DataFrame(rows, schema=ATOMS_SCHEMA, orient="row")
