"""PDB file adapter."""

from warnings import warn

from ..core import Structure
from ..services.loaders import StructureLoader, StructureTIn
from .structure import load_structure, parse_structure


class PDBLoader(StructureLoader):
    """Load structure data from a PDB file or URL.

    Fall back to PDBx/mmCIF if the file cannot be parsed as PDB.

    Attributes:
        chain: Chain that holds the protein. Default is "A".
    """

    def __call__(self, data: StructureTIn) -> Structure:
        """Load structure data from a PDB file or URL."""
        match self._load_type(data):
            case "file":
                text = load_structure(data)
            case _:
                raise ValueError(f"{type(self).__name__} cannot load {data!r}.") from None

        try:
            fmt = "pdb"
            parsed = parse_structure(text, fmt, data)
        except ValueError:
            warn(f"Unable to parse {data!r} as PDB; fall back to mmCIF.", stacklevel=2)
            fmt = "mmcif"
            parsed = parse_structure(text, fmt, data)

        return Structure(text, self.chain, parsed, fmt=fmt)
