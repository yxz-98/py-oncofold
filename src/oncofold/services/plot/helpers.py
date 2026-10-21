"""Helper functions for visualizations."""

import colorsys
from collections.abc import Iterable
from typing import Literal

import numpy as np
import seaborn as sns

from ...adapters.interpro import Domain
from ...core import Result

type DomainRow = tuple[int, list[Domain]]  # row index, list of domains
type SigColType = Literal["fdr_over_bg", "fdr_over_rest", "q_value"]

COLOR_SMR = "#ffcc66"


def _default_sig_col(result: Result) -> SigColType:
    """First non-empty significance column in `result.frame`."""
    sig_cols: tuple[SigColType, ...] = ("fdr_over_bg", "fdr_over_rest", "q_value")
    col: SigColType | None = next(
        (
            c
            for c in sig_cols
            if c in result.frame.columns and result.frame[c].null_count() < result.frame.height
        ),
        None,
    )
    if col is None:
        raise ValueError("No significance column found in `result.frame`.")

    return col


def _sig_col_name(col: SigColType) -> str:
    """Convert to readable name for a significance column."""
    return col.replace("_", " ").title().replace("Fdr", "FDR").replace("Q Value", "q-value")


def _neg_log10_label(col: SigColType) -> str:
    """Axis label for a `-log10` significance column."""
    return rf"$-\log_{{10}}$({_sig_col_name(col)})"


def _pack_domain_into_rows(
    domains: list[Domain],
    domain_stacking_n: int = 1,
) -> list[DomainRow]:
    """Greedily pack domains into rows."""
    if not domains:
        return []

    sorted_domains = sorted(domains, key=lambda d: (d[2], -(d[3] - d[2])))

    rows: list[DomainRow] = []
    for n in range(1, domain_stacking_n + 1):
        left_domains: list[Domain] = []
        current_row: list[Domain] = []

        for accession, name, start, end in sorted_domains:
            if not current_row or start >= current_row[-1][3]:
                current_row.append((accession, name, start, end))
            else:
                left_domains.append((accession, name, start, end))

        rows.append((n, current_row))
        sorted_domains = left_domains

        if n >= domain_stacking_n or not sorted_domains:
            break

    return rows


def _domain_colors(accessions: Iterable[str], palette: str = "hls") -> dict[str, str]:
    """Map InterPro accessions to hex colors from a seaborn `palette`.

    Purple/pink colors are removed from the palette to avoid visual conflicts
    with reserved colors.
    """
    accs = sorted(set(accessions))
    if not accs:
        return {}

    # Oversample colors
    rgb = sns.color_palette(palette, len(accs) * 2)
    hsv = [colorsys.rgb_to_hsv(r, g, b) for r, g, b in rgb]
    h, s, v = np.array([[h * 360, s, v] for h, s, v in hsv]).T

    # Mask out purple/pink colors on the color wheel
    mask = (h >= 260) & (h <= 320) & (s >= 0.15) & (v > 0.1)
    clean = [c for c, m in zip(rgb, mask, strict=True) if not m] or list(rgb)

    # Spread picks to avoid same color for adjacent domains
    picks = np.linspace(0, len(clean) - 1, len(accs)).round().astype(int)

    return dict(zip(accs, sns.color_palette([clean[i] for i in picks]).as_hex(), strict=True))
