"""OncoFold services to build core objects."""

import dataclasses
import logging
from collections.abc import Sequence
from pathlib import Path

import polars as pl

from ..adapters.hgnc import fetch_uniprot_accession
from ..adapters.uniprot import fetch_gene_name, fetch_protein_length
from ..core import Mutation, Reference
from .loaders import MutationLoader, MutationTIn, ReferenceLoader, ReferenceTIn

logger = logging.getLogger(__name__)


def build_mutation(
    loader: MutationLoader,
    data: MutationTIn,
    sample_col: str = "Tumor_Sample_Barcode",
    label: str | None = None,
    genes: str | Sequence[str] | None = None,
    silent_classes: str | Sequence[str] | None = None,
) -> Mutation:
    """Build `Mutation` object with the specified adapter.

    Args:
        loader: The loader to use to build the `Mutation` object.
        data: The data to load from.
        sample_col: The column containing sample/donor unique identifiers.
        label: The label to assign to the `Mutation` object as cohort name.
        genes: The genes to filter the `Mutation` object by Hugo symbol.
        silent_classes: `Variant_Classification` value(s) of synonymous mutations,
            used when `HGVSp` and the atlas `codon` cannot tell. Empty to not use the column.

    Returns:
        A `Mutation` object.
    """
    frame = loader(data)

    if genes is not None:
        genes = [genes] if isinstance(genes, str) else genes
        frame = frame.filter(pl.col("Hugo_Symbol").is_in(genes))

    if label is None and isinstance(data, (str, Path)):
        label = Path(data).stem

    silent_classes = (
        (silent_classes,)
        if isinstance(silent_classes, str)
        else tuple(silent_classes)
        if silent_classes is not None
        else None
    )

    return Mutation(frame, sample_col=sample_col, label=label, silent_classes=silent_classes)


def build_reference(
    loader: ReferenceLoader,
    data: ReferenceTIn = None,
    structs: dict[str, Path | str | None] | None = None,
    resolve: bool = True,
) -> Reference:
    """Build `Reference` object with the specified adapter.

    Args:
        loader: The loader to use to build the `Reference` object.
        data: The data to load from.
        structs: The structures to load from.
        resolve: Whether to resolve gaps in `Reference.entries`.

    Returns:
        A `Reference` object.
    """
    if structs is None:
        structs = {}
    entries, coords, props = loader(data)

    reference = Reference(entries=entries, coords=coords, props=props, structs=structs)
    if resolve:
        reference = resolve_entries(reference)

    return reference


def resolve_entries(reference: Reference) -> Reference:
    """Resolve the entries in the `Reference`.

    The entries frame is expected to have the following columns:

    | uniprot: The UniProt accession.
    | gene: The gene name.
    | length: The protein length.

    This function will automatically fetch the missing values at best effort.

    Args:
        reference: The `Reference` to resolve.

    Returns:
        A `Reference` with entries resolved.
    """
    entries = reference.entries
    if "length" not in entries.collect_schema().names():
        entries = entries.with_columns(length=pl.lit(None, dtype=pl.Int64))
    entries = (
        entries.with_columns(
            uniprot=(
                pl.when(pl.col("uniprot").is_null())
                .then(pl.col("gene").map_elements(fetch_uniprot_accession, return_dtype=pl.String))
                .otherwise(pl.col("uniprot"))
            )
        )
        .with_columns(
            gene=(
                pl.when(pl.col("gene").is_null())
                .then(pl.col("uniprot").map_elements(fetch_gene_name, return_dtype=pl.String))
                .otherwise(pl.col("gene"))
            )
        )
        .with_columns(
            length=(
                pl.when(pl.col("length").is_null())
                .then(pl.col("uniprot").map_elements(fetch_protein_length, return_dtype=pl.Int64))
                .otherwise(pl.col("length"))
            )
        )
    ).collect(engine="streaming")

    if dropped := entries.filter(pl.col("uniprot").is_null())["gene"].to_list():
        logger.warning("Dropped genes with no UniProt accession: %s.", ", ".join(dropped))

    return dataclasses.replace(reference, entries=entries.drop_nulls("uniprot").lazy())
