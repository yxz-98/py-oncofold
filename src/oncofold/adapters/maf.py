"""MAF file adapter."""

import re
from pathlib import Path
from typing import override

import polars as pl
from polars._dependencies import pandas as pd

from ..services.build import MutationLoader

MAF_COLUMNS_MAPPING = {
    "Hugo_Symbol": [
        r"^hugo[\W_]*symbols?$",
        r"^gene[\W_]*symbol$",
        r"^gene[\W_]*names?$",
    ],
    "Start_Position": [r"^start[\W_]*position$", r"^start[\W_]*pos$", r"^start$"],
    "End_Position": [r"^end[\W_]*position$", r"^end[\W_]*pos$", r"^end$"],
    "Reference_Allele": [
        r"^reference[\W_]*allele$",
        r"^normal[\W_]*allele$",
        r"^wt[\W_]*allele$",
        r"^ref$",
    ],
    "Tumor_Seq_Allele2": [
        r"^tumor[\W_]*seq[\W_]*allele2$",
        r"^tumor[\W_]*allele2$",
        r"^alt[\W_]*allele$",
        r"^alt$",
    ],
    "Tumor_Sample_Barcode": [r"^tumor[\W_]*sample[\W_]*barcode$"],
    "Variant_Classification": [r"^variant[\W_]*classification$"],
    "HGVSp_Short": [r"^hgvsp[\W_]*short$"],
    "HGVSp": [r"^hgvsp$"],
}

MAF_INTEGER_COLUMNS = {
    "Start_Position",
    "End_Position",
}


def load_maf(maf: str | Path | pl.LazyFrame | pl.DataFrame | pd.DataFrame) -> pl.LazyFrame:
    """Load a MAF file or dataframe.

    The file can be a MAF, TSV or `pd.DataFrame`, `pl.DataFrame`, `pl.LazyFrame` if already loaded.
    Columns should be named following the GDC MAF Format v1.0.0.
    Accepts diverse input column names and renames them to the GDC MAF Format v1.0.0.
    Alias matching is best effort and may pick the wrong column.
    Thus, it is strongly recommended to use standard GDC column names.

    Args:
        maf: Path to a MAF file (flexible extension, but must be tab-delimited file),
            or an already loaded `pl.LazyFrame`, `pl.DataFrame` or `pd.DataFrame`.

            Required columns:

            * `Hugo_Symbol`
            * `Start_Position`
            * `End_Position`

    Returns:
        A `pl.LazyFrame` of loaded MAF with columns renamed if needed.
    """
    if isinstance(maf, pd.DataFrame):
        header = list(maf.columns)
    elif isinstance(maf, (pl.DataFrame, pl.LazyFrame)):
        header = maf.collect_schema().names()
    else:
        maf = Path(maf) if isinstance(maf, str) else maf
        if not maf.is_file():
            raise FileNotFoundError(f"MAF file not found: {maf}.")
        maf = pl.scan_csv(
            maf,
            separator="\t",
            comment_prefix="#",
            has_header=True,
            infer_schema_length=0,
            ignore_errors=False,
            null_values=["", "NA", "N/A", "."],
        )
        header = maf.collect_schema().names()
    if not header:
        raise ValueError("MAF input is empty or invalid.")

    # Rename columns to the GDC MAF Format
    rename_map = {c: c for c in header}
    for canonical, patterns in MAF_COLUMNS_MAPPING.items():
        if canonical in header:
            continue
        col = next(
            (c for p in patterns for c in header if re.fullmatch(p, c, flags=re.IGNORECASE)),
            None,
        )
        if col is not None:
            rename_map[col] = canonical

    if isinstance(maf, pd.DataFrame):
        scan = pl.from_pandas(maf).lazy()
    else:
        scan = maf if isinstance(maf, pl.LazyFrame) else maf.lazy()

    scan = scan.rename(rename_map).cast(
        {c: pl.Int64 for c in MAF_INTEGER_COLUMNS if c in rename_map.values()}, strict=False
    )

    return scan


class MAFLoader(MutationLoader):
    """Load mutations from a MAF file or frame."""

    @override
    def __call__(
        self, data: str | Path | pl.LazyFrame | pl.DataFrame | pd.DataFrame
    ) -> pl.LazyFrame:
        return load_maf(data)
