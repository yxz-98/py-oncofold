"""PDBx/mmCIF file adapter."""

from warnings import warn

from ..core import Structure
from ..services.loaders import StructureLoader, StructureTIn
from .structure import load_structure, parse_structure


class MMCIFLoader(StructureLoader):
    """Load structure data from a PDBx/mmCIF file or URL.

    Fall back to PDB if the file cannot be parsed as PDBx/mmCIF.

    Attributes:
        chain: Chain that holds the protein. Default is "A".
    """

    def __call__(self, data: StructureTIn) -> Structure:
        """Load structure data from a PDBx/mmCIF file or URL."""
        match self._load_type(data):
            case "file":
                text = load_structure(data)
            case _:
                raise ValueError(f"{type(self).__name__} cannot load {data!r}.") from None

        try:
            return parse_structure(text, "mmcif", data, self.chain)
        except ValueError:
            warn(f"Unable to parse {data!r} as mmCIF; fall back to PDB.", stacklevel=2)
            return parse_structure(text, "pdb", data, self.chain)
