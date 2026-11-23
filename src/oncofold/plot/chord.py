"""Contact chords between residue positions, drawn above the lollipop sticks."""

import warnings
from collections.abc import Iterable, Mapping, Sequence

import numpy as np
from Bio.PDB.NeighborSearch import NeighborSearch
from matplotlib.collections import LineCollection

from ..adapters import AlphaFoldLoader
from ..adapters.interpro import Domain
from .helpers import _domain_rgb

# Fewest number of residues apart in sequence before a chord is drawn
# See `lollipop.chord_min_separation` or https://predictioncenter.org/casp15/doc/rr_help.html
MIN_CHORD_CONTACT_DIST = 6


def _contact_pairs(
    uniprot: str, positions: Iterable[int], cutoff: float, min_separation: int
) -> list[tuple[int, int]]:
    """Find pairs of `positions` with any two atoms in contact in the AlphaFold model."""
    if min_separation < 1:
        raise ValueError(f"Invalid `min_separation` {min_separation!r}; use 1 or more.")
    try:
        structure = AlphaFoldLoader()(uniprot)
    except (OSError, ValueError) as e:
        warnings.warn(
            f"Skipping drawing chords. No AlphaFold model of {uniprot!r}: {e}.", stacklevel=3
        )
        return []
    positions = set(positions)
    atoms = [
        atom
        for residue in structure[0][structure.chain]
        if residue.id[0] == " " and residue.id[1] in positions
        for atom in residue
    ]
    residue_pairs = NeighborSearch(atoms).search_all(cutoff, level="R") or []
    pairs = (sorted((a.id[1], b.id[1])) for a, b in residue_pairs)
    return sorted({(start, end) for start, end in pairs if end - start >= min_separation})


def _draw_chord_lines(
    contacts: list[tuple[int, int]],
    domains: Sequence[Domain],
    domain_colors: Mapping[str, str],
) -> LineCollection:
    """Draw half-ellipse chords connecting residues in contact."""
    max_span = max(end - start for start, end in contacts)
    theta = np.linspace(np.pi, 0, 100)
    fade = np.linspace(0, 1, len(theta) - 1)[:, None]

    segments: list[np.ndarray] = []
    colors: list[np.ndarray] = []
    for start, end in sorted(contacts, key=lambda c: c[1] - c[0], reverse=True):
        points = np.column_stack(
            [
                (start + end) / 2 + 0.5 + (end - start) / 2 * np.cos(theta),
                np.sqrt((end - start) / max_span) * np.sin(theta),
            ]
        )
        segments.extend(np.stack([points[:-1], points[1:]], axis=1))
        colors.extend(
            (1 - fade) * _domain_rgb(start, domains, domain_colors)
            + fade * _domain_rgb(end, domains, domain_colors)
        )

    return LineCollection(segments, colors=colors, linewidths=0.8, alpha=0.6)
