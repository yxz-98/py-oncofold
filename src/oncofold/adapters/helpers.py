"""Helper functions for adapters.

Recommended to use for adapters with web requests.
"""

import logging
from collections.abc import Callable
from functools import wraps
from urllib.error import HTTPError

import polars as pl
from Bio.PDB.Structure import Structure as BioStructure

from ..core.schemas import ATOMS_SCHEMA

logger = logging.getLogger(__name__)


def retry[**P, T](max_tries: int = 3) -> Callable[[Callable[P, T]], Callable[P, T]]:
    """Call `func` up to `max_tries` times.

    `max_tries` includes the first call. Raise the last error if all tries fail.
    """

    def decorator(func: Callable[P, T]) -> Callable[P, T]:

        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            for _ in range(max_tries - 1):
                try:
                    return func(*args, **kwargs)
                except OSError as e:
                    if isinstance(e, HTTPError) and e.code in (400, 404):
                        raise

            return func(*args, **kwargs)

        return wrapper

    return decorator


def skip_on_error[**P, T](func: Callable[P, T | None]) -> Callable[P, T | None]:
    """Return None with a warning instead of raising when `func` fails."""

    @wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> T | None:
        try:
            return func(*args, **kwargs)
        except (OSError, ValueError) as e:
            logger.warning("Skipped %s%r: %s", func.__name__, args, e)
            return None

    return wrapper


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
        )
        for chain in model
        for residue in chain
        for atom in residue
    ]

    return pl.DataFrame(rows, schema=ATOMS_SCHEMA, orient="row")
