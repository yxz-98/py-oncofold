"""Lollipop plot with highlighted regions and domains."""

import re
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.backend_bases import RendererBase
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.axes_grid1 import make_axes_locatable
from mpl_toolkits.axes_grid1.axes_size import Fixed

from ..adapters import fetch_interpro
from ..adapters.interpro import Domain
from ..core import Mutation, Reference
from ..core.annotation import annotate
from .chord import MIN_CHORD_CONTACT_DIST, _contact_pairs, _draw_chord_lines
from .helpers import DomainRow, _domain_colors, _pack_domain_into_rows, _resolve_gene_entries

# Constants
COLOR_SMR = "#ffcc66"
DOMAIN_TEXT_PT = 8  # domain font size and row height


def lollipop(
    mutation: Mutation,
    reference: Reference,
    gene: str,
    domains: bool | list[Domain] = True,
    show_domain_ids: bool = False,
    domain_stacking_n: int = 1,
    domain_palette: str = "hls",
    simplify_domains: bool = True,
    var_col: str | None = None,
    var_palette: str = "tab20",
    show_legend: bool = True,
    show_chords: bool = True,
    chord_contact_cutoff: float | None = 4.0,
    chord_min_separation: int = MIN_CHORD_CONTACT_DIST,
    chord_all_positions: bool = False,
    ax: Axes | None = None,
) -> Axes:
    """Lollipop plot with highlighted regions and domains for one gene in a given cohort.

    Highlighted regions are shaded; domains are annotated on the track. Mutations are colored
    by `var_col`. With `show_chords`, chords above the sticks connect positions that
    are in contact in the AlphaFold model. Only SNVs are shown.

    Args:
        mutation: `Mutation` object to plot.
        reference: `Reference` object for annotation and highlighted regions.
        gene: Hugo symbol or UniProt accession to plot.
            Must be in `reference`; missing accession and length are fetched
            from HGNC and UniProt.
        domains: Whether and which domains to draw as tracks below the sticks.

            | `True`: fetch the domains from InterPro.
            | `False`: no domains are drawn.
            | List of `(accession, name, start, end)` as `tuple[str, str, int, int]`:
              draw the provided domains.
        show_domain_ids: Whether to show domain IDs. False shows only the domain name.
        domain_stacking_n: Maximum number of domain rows.
        domain_palette: Color palette for domains accepted by `seaborn.color_palette`.
        simplify_domains: If True, label domains with their InterPro short name;
            otherwise, with the full name.
        var_col: Column in `mutation.frame` to color mutations by. `None` for no coloring.
        var_palette: Color palette for `var_col` values accepted by `seaborn.color_palette`.
        show_legend: Whether to show a legend for `var_col`.
        show_chords: Whether to show chords connecting positions in contact in 3D space.
        chord_contact_cutoff: Distance in angstroms used to consider two positions in contact.
        chord_min_separation: Fewest number of residues apart in sequence before a chord is drawn.
            According to CASP15, residues less than 6 residues apart are generally in contact
            associated with secondary structure:
            See https://predictioncenter.org/casp15/doc/rr_help.html
            Chords connect only positions at least 6 residues apart by default.
        chord_all_positions: Whether to connect all residue positions in contact.
            `False` connects only mutated positions.
        ax: Existing Axes; if None, creates a 10x3.2 figure.

    Returns:
        Axes: The Axes with the plot drawn.
    """
    if var_col is not None and var_col not in mutation.frame.collect_schema().names():
        raise ValueError(f"Column {var_col!r} not found in `mutation.frame`.")

    gene_reference, gene, uniprot, length = _resolve_gene_entries(reference, gene)

    mutation_df = (
        annotate(mutation, reference)
        .filter(pl.col("Hugo_Symbol") == gene)
        .collect(engine="streaming")
    )
    if mutation_df.is_empty():
        raise ValueError(f"No mutations to plot for {gene!r}.")

    # Add `var_col` column
    if var_col is not None and var_col not in mutation_df.columns:
        keys = ["Hugo_Symbol", "Start_Position", "End_Position", mutation.sample_col]
        mutation_df = mutation_df.join(
            mutation.frame.select(*keys, var_col).unique().collect(engine="streaming"),
            on=keys,
            how="left",
        )

    # Fall back to the highest mutated position when no protein length
    if length is None:
        length = cast(int, mutation_df["aa_pos"].max())

    domain_list = (
        (domains if isinstance(domains, list) else fetch_interpro(uniprot, simplify_domains) or [])
        if domains and domain_stacking_n >= 1
        else []
    )
    highlights = (
        None
        if gene_reference.props is None
        else gene_reference.span().collect(engine="streaming").filter(pl.col("uniprot") == uniprot)
    )
    contacts = (
        []
        if not show_chords or chord_contact_cutoff is None
        else _contact_pairs(
            uniprot,
            range(1, length + 1) if chord_all_positions else mutation_df["aa_pos"].drop_nulls(),
            chord_contact_cutoff,
            chord_min_separation,
        )
    )

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 3.2))

    packed_domains = _pack_domain_into_rows(domain_list, domain_stacking_n)
    _draw_panel(
        mutation_df=mutation_df,
        highlights=highlights,
        contacts=contacts,
        protein_len=length,
        domains=packed_domains,
        var_col=var_col,
        show_domains=bool(packed_domains),
        show_domain_ids=show_domain_ids,
        domain_palette=domain_palette,
        var_palette=var_palette,
        title=f"{gene} ({uniprot}), {length} aa",
        legend=show_legend,
        panel_ax=ax,
    )

    return ax


def _draw_panel(
    domains: list[DomainRow],
    mutation_df: pl.DataFrame,
    highlights: pl.DataFrame | None,
    contacts: list[tuple[int, int]],
    protein_len: int,
    var_col: str | None,
    show_domains: bool,
    show_domain_ids: bool,
    domain_palette: str,
    var_palette: str,
    title: str,
    legend: bool,
    panel_ax: Axes,
) -> None:
    """Draw one gene's lollipop panel into `panel_ax`.

    Inherits the parameters from `lollipop()`.
    """
    all_domains = [d for _, row_domains in domains for d in row_domains]
    accessions = {d[0] for d in all_domains}
    domain_color_map = _domain_colors(accessions, domain_palette)

    # Domain track logic
    domain_ax = None
    divider = None
    n_rows = len(domains)
    if show_domains and domains:
        # Each row is ~3 label lines tall
        row_in = 3 * DOMAIN_TEXT_PT / 72  # 72 pt/in
        divider = make_axes_locatable(panel_ax)
        domain_ax = divider.append_axes(
            "bottom", size=Fixed(row_in * n_rows), pad=0.05, sharex=panel_ax
        )

        domain_ax.set_xlim(0, protein_len + 1)
        domain_ax.set_ylim(0, n_rows)
        domain_ax.set_yticks([])
        domain_ax.tick_params(axis="x", length=0)
        domain_ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
        domain_ax.figure.canvas.draw()  # render and transform to measure text width
        renderer = domain_ax.figure.canvas.get_renderer()

        for row, row_domains in domains:
            for accession, name, start, end in row_domains:
                width = end - start + 1
                domain_ax.add_patch(
                    Rectangle(
                        xy=(start, row - 1),
                        width=width,
                        height=1.0,
                        color=domain_color_map.get(accession, "#bbbbbb"),
                        alpha=0.8,
                        clip_on=False,
                        zorder=2,
                    )
                )

                label = name if not show_domain_ids else f"{name} - {accession}"
                txt = domain_ax.text(
                    x=start + width / 2,
                    y=row - 0.5,
                    s=label,
                    ha="center",
                    va="center",
                    fontsize=DOMAIN_TEXT_PT,
                    zorder=3,
                    color="black",
                )
                box_px = abs(
                    domain_ax.transData.transform((end + 1, 0))[0]
                    - domain_ax.transData.transform((start, 0))[0]
                )
                if txt.get_window_extent(renderer).width > box_px:
                    # Soft-wrap labels with greedy word packing to fit the box width
                    lines = _wrap_domain_lines(txt, renderer, name.split(), " ", box_px)

                    # Drop "-" between name and accession if lengthy
                    if show_domain_ids:
                        txt.set_text(f"{lines[-1]} - {accession}")
                        if txt.get_window_extent(renderer).width <= box_px:
                            lines[-1] = f"{lines[-1]} - {accession}"
                        else:
                            lines.append(accession)
                    txt.set_text("\n".join(lines))

                    # Shrink domain label to fit box height
                    box_h = abs(
                        domain_ax.transData.transform((0, 1))[1]
                        - domain_ax.transData.transform((0, 0))[1]
                    )
                    ext = txt.get_window_extent(renderer)
                    scale = min(box_px / ext.width, box_h / ext.height)
                    if scale < 1.0:
                        txt.set_fontsize(max(5.0, DOMAIN_TEXT_PT * scale))

                    # Wrap domain label text if still too wide
                    if (
                        DOMAIN_TEXT_PT * scale < 5.0
                        and txt.get_window_extent(renderer).width > box_px
                    ):
                        best, widest, limit = [], float("inf"), box_px
                        while True:
                            wrapped = []
                            for line in lines:
                                parts = re.split(r"(?<=[_-])(?=\S)", line)
                                wrapped += _wrap_domain_lines(txt, renderer, parts, "", limit)
                            txt.set_text("\n".join(wrapped))
                            ext = txt.get_window_extent(renderer)
                            if best and (ext.height > box_h or ext.width >= widest):
                                break
                            best, widest = wrapped, ext.width
                            limit = widest - 1
                        txt.set_text("\n".join(best))

    # SMR shading; `end` is inclusive, residue `p` occupies [p, p + 1)
    for row in [] if highlights is None else highlights.iter_rows(named=True):
        start, end = int(row["start"]), int(row["end"])
        panel_ax.axvspan(start, end + 1, color=COLOR_SMR, alpha=0.35, linewidth=0, zorder=0)

    # Mutation sticks
    counts_grouped_by = ["aa_pos"] if var_col is None else ["aa_pos", var_col]
    ylim = 1
    if not mutation_df.is_empty():
        counts = mutation_df.group_by(counts_grouped_by).agg(n=pl.len()).sort(counts_grouped_by)
        var_types = (
            [None]
            if var_col is None
            else sorted(counts[var_col].unique().to_list(), key=lambda v: (v is None, v))
        )
        var_colors = sns.color_palette(var_palette, len(var_types))

        for i, var_type in enumerate(var_types):
            var_color = "#bbbbbb"
            if var_col is None:
                sub = counts
            elif var_type is None:
                sub = counts.filter(pl.col(var_col).is_null())
            else:
                sub = counts.filter(pl.col(var_col) == var_type)
                var_color = var_colors[i]

            x = sub["aa_pos"].to_numpy() + 0.5  # center of residue
            y = sub["n"].to_numpy()
            panel_ax.vlines(x, 0, y, colors=var_color, linewidth=1.0, alpha=0.9)
            panel_ax.scatter(x, y, color=var_color, s=18, zorder=3, label=var_type)

        ylim = max(1, int(cast(int, counts["n"].max())))

    # Contact chords above sticks
    chord_ax = None
    if contacts:
        chord_ax = (divider or make_axes_locatable(panel_ax)).append_axes(
            "top", size=Fixed(0.6), pad=0.05, sharex=panel_ax
        )
        chord_ax.set_ylim(0, 1)
        chord_ax.set_axis_off()
        chord_ax.add_collection(_draw_chord_lines(contacts, all_domains, domain_color_map))

    # Styling
    panel_ax.set_xlim(1, protein_len + 1)
    if ylim >= 20:
        panel_ax.set_yscale("function", functions=(np.sqrt, np.square))
        ticks = sorted({int(float(f"{t:.1g}")) for t in np.linspace(0, np.sqrt(ylim), 5) ** 2})
        panel_ax.set_yticks(ticks)
        panel_ax.set_ylim(0, max(ylim * 1.2 + 0.5, ticks[-1]))
    else:
        panel_ax.set_ylim(0, ylim * 1.2 + 0.5)
        panel_ax.yaxis.set_major_locator(MaxNLocator(integer=True))

    (chord_ax if chord_ax is not None else panel_ax).set_title(title)
    panel_ax.spines[["top", "right"]].set_visible(False)

    if domain_ax is not None:
        panel_ax.tick_params(labelbottom=False)

    label_ax = domain_ax if domain_ax is not None else panel_ax
    label_ax.set_xlabel("Amino acid position")
    panel_ax.set_ylabel("Mutation count")

    if legend and var_col is not None and not mutation_df.is_empty():
        panel_ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)


def _wrap_domain_lines(
    txt: Text, renderer: RendererBase, parts: list[str], sep: str, limit: float
) -> list[str]:
    """Join `parts` with `sep` into as few lines as possible for wrapping domain text."""
    lines, current = [], parts[0]
    for part in parts[1:]:
        txt.set_text(current + sep + part)
        if txt.get_window_extent(renderer).width <= limit:
            current += sep + part
        else:
            lines.append(current)
            current = part
    lines.append(current)
    return lines
