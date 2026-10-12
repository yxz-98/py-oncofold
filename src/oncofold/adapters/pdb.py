"""PDB file adapter."""

from pathlib import Path


def load_pdb(pdb: Path | str) -> str:
    """Load one PDB file.

    Args:
        pdb: Path to PDB file.

    Returns:
        PDB file content.
    """
    if isinstance(pdb, str):
        pdb = Path(pdb).resolve()
    if not pdb.is_file():
        raise FileNotFoundError(f"PDB file not found: {pdb}.")

    pdb_text = pdb.read_text()

    return pdb_text


def check_pdb(pdb_text: str, pdb_path: Path | str) -> None:
    """Check if a PDB file is valid.

    Args:
        pdb_text: The PDB file content.
        pdb_path: The path or URL to the PDB file; only used for error messages.
    """
    atoms = [line for line in pdb_text.splitlines() if line.startswith("ATOM")]
    if not atoms or any(len(line) < 66 for line in atoms):
        raise ValueError(f"{pdb_path} has no ATOM records of at least 66 characters.")
    try:
        for line in atoms:
            _ = int(line[22:26]), float(line[30:38]), float(line[38:46]), float(line[46:54])
    except ValueError:
        raise ValueError(f"{pdb_path} has bad residue numbers or coordinates.") from None
