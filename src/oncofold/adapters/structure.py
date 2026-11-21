"""Structure file adapters."""

import io
from pathlib import Path
from typing import Literal, cast
from urllib.request import urlopen

from Bio.PDB.MMCIFParser import MMCIFParser
from Bio.PDB.PDBParser import PDBParser
from Bio.PDB.StructureBuilder import StructureBuilder
from validators import url as is_url

from ..core import Structure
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


def parse_structure(
    text: str, fmt: Literal["pdb", "mmcif"], id: Path | str, chain: str
) -> Structure:
    """Parse a PDB or PDBx/mmCIF file into a `Structure` object.

    Args:
        text: The PDB or PDBx/mmCIF file content.
        fmt: The format of `text`.
        id: The ID for the structure; see `PDBParser.get_structure` and `MMCIFParser.get_structure`.
        chain: Chain that holds the protein.

    Returns:
        Structure: The parsed structure; see `Structure`.
    """
    builder = _StructureBuilder(text, chain, fmt)
    match fmt:
        case "pdb":
            parser = PDBParser(QUIET=True, structure_builder=builder)
        case "mmcif":
            parser = MMCIFParser(QUIET=True, structure_builder=builder)
        case _:
            raise ValueError(f"Invalid format: {fmt}.")

    structure = cast(Structure, parser.get_structure(str(id), io.StringIO(text)))
    if not (structure.atoms["record"] == "ATOM").any():
        raise ValueError(f"No ATOM records in {id} when parsed as {fmt}.")

    return structure


class _StructureBuilder(StructureBuilder):
    """OncoFold `Structure` builder.

    Inherits from `Bio.PDB.StructureBuilder`. See `core.models.Structure` for more details.
    """

    def __init__(self, struct: str, chain: str, fmt: str) -> None:
        super().__init__()
        self._fields = (struct, chain, fmt)

    def init_structure(self, structure_id: str) -> None:
        """Initialize a new `Structure` with given ID."""
        self.structure = Structure(structure_id, *self._fields)
