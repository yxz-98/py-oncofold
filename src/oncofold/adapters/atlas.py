"""OncoFold atlas adapter."""

import re
from collections.abc import Iterable
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path
from typing import cast
from urllib.parse import urlparse
from urllib.request import urlopen, urlretrieve

import polars as pl
from platformdirs import user_cache_dir
from polars._dependencies import pandas as pd
from validators import url as is_url

from ..core.schemas import COORDS_COLUMNS, ENTRIES_COLUMNS, PROPS_COLUMNS
from ..services.loaders import ReferenceLoader, ReferenceTIn, ReferenceTOut

DEFAULT_ATLAS_URL = "https://storage.googleapis.com/oncofold-download/oncofold-atlas-v1.0.tsv.gz"

CACHE_DIR = Path(
    user_cache_dir("oncofold", "yxz", version("py-oncofold"), ensure_exists=True)
).resolve()


def cache_atlas(
    url: str | None = None,
    cache_dir: str | Path | None = None,
    checksum: str | None = None,
) -> Path:
    """Cache the atlas in the cache directory.

    Args:
        url: The URL from which to download the atlas file to cache.
            If None, OncoFold's AllMutations atlas will be cached.
            The atlas file should be a gzipped or uncompressed, tab-delimited file.
            Atlas will be replaced if a URL is provided.
        cache_dir: Where to cache the atlas. If None, atlas will be cached
            in the user's cache directory depending on the operating system. Generally,
            cache directory is located at:

            | Linux: ~/.cache/oncofold/<version>
            | macOS: ~/Library/Caches/oncofold/<version>
            | Windows: %LOCALAPPDATA%/yxz/oncofold/Cache/<version>

        checksum: The checksum of the atlas file. OncoFold's atlas will be checked
            automatically and anything provided will be ignored.
            Custom atlas will only be checked if the `checksum` is provided.

    Returns:
        The path to the cached atlas file. If atlas is already cached,
        the path to the cached file will be returned.
    """
    if cache_dir is None:
        cache_dir = CACHE_DIR
    else:
        cache_dir = Path(cache_dir).resolve() if isinstance(cache_dir, str) else cache_dir

    if url is None:
        url = DEFAULT_ATLAS_URL
    if url == DEFAULT_ATLAS_URL:
        with urlopen(f"{url}.sha256") as response:
            checksum = str(re.findall(r"[0-9a-f]{64}", response.read().decode())[0])

        atlas = cache_dir / Path(urlparse(url).path).name
        if atlas.exists():
            if _checksum(atlas, checksum, raise_error=False):
                return atlas
            else:
                atlas.unlink()
    elif not is_url(url):
        raise ValueError("Invalid atlas URL. Please provide a valid URL to the atlas file.")

    if not cache_dir.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
    local_path, _ = urlretrieve(url, cache_dir / Path(urlparse(url).path).name)

    if checksum is not None:
        _checksum(Path(local_path), checksum, raise_error=True)

    return Path(local_path)


def load_atlas(
    atlas: str | Path | pl.LazyFrame | pl.DataFrame | pd.DataFrame | None = None,
) -> pl.LazyFrame:
    """Load OncoFold atlas from a path, a URL or the default download.

    Args:
        atlas: The URL or path to the Atlas file.
            If a URL, atlas will be cached in the cache directory.
            See `cache_atlas` for more details.
            If a path, atlas will be loaded from the provided path.
            If None, the default OncoFold atlas will be loaded.

            Atlas is either a gzipped or uncompressed tab delimited file with the following columns:

            | uniprot: UniProt accession
            | gene: Hugo symbol
            | length: Amino acid length (optional)
            | aa_pos: Amino acid position number
            | aa_ref: Reference amino acid (optional)
            | codon: Reference codon on the coding strand (optional);
                needs all three `genome_pos` to identify synonymous mutations.
            | genome_pos: Comma-joined genome positions of the residue
            | background_rate: Background rate (optional)
            | state: Amino acid state for determining region of interest
    """
    if is_url(atlas) or atlas is None:
        atlas = cache_atlas(cast(str | None, atlas))

    if isinstance(atlas, pd.DataFrame):
        atlas = pl.from_pandas(atlas).lazy()
    elif isinstance(atlas, pl.DataFrame):
        atlas = atlas.lazy()
    elif isinstance(atlas, pl.LazyFrame):
        pass
    else:
        atlas = Path(atlas) if isinstance(atlas, str) else atlas
        atlas = pl.scan_csv(str(atlas.resolve()), separator="\t")

    return atlas


def _checksum(file: Path, checksum: str, raise_error: bool = True) -> bool:
    """Check if the file checksum is valid."""
    with open(file, "rb") as f:
        if file_digest(f, "sha256").hexdigest() != checksum:
            if raise_error:
                raise ValueError("Invalid atlas checksum.")
            else:
                return False

    return True


class AtlasLoader(ReferenceLoader):
    """Load reference data from an Atlas file.

    The Atlas file will be split into entries, coords and props.
    Rows will be dropped if all of the required columns are null.
    """

    def __call__(self, data: ReferenceTIn = None) -> ReferenceTOut:
        """Load reference data from an Atlas file."""
        atlas_tb = load_atlas(data)
        entries_cols = self._exist_cols(atlas_tb, ENTRIES_COLUMNS.union({"length"}))
        coords_cols = self._exist_cols(atlas_tb, COORDS_COLUMNS.union({"aa_ref", "codon"}))
        props_cols = self._exist_cols(atlas_tb, PROPS_COLUMNS.union({"background_rate"}))

        entries = self._drop_nulls(
            self._add_optional_columns(
                atlas_tb.select(entries_cols).unique(maintain_order=True), ["length"]
            ),
            list(ENTRIES_COLUMNS),
        )
        coords = (
            self._drop_nulls(
                self._add_optional_columns(atlas_tb.select(coords_cols), ["aa_ref", "codon"]),
                list(COORDS_COLUMNS),
            )
            .group_by(["uniprot", "aa_pos"])
            .agg(
                genome_pos=pl.col("genome_pos").first().str.split(",").cast(pl.List(pl.Int64)),
                aa_ref=pl.col("aa_ref").first(),
                codon=pl.col("codon").first(),
            )
        )
        props = (
            self._drop_nulls(
                self._add_optional_columns(atlas_tb.select(props_cols), ["background_rate"]),
                list(PROPS_COLUMNS),
            )
            .group_by(["uniprot", "aa_pos"], maintain_order=True)
            .agg(
                background_rate=pl.when(pl.col("background_rate").count() > 0).then(
                    pl.col("background_rate").sum()
                ),
                state=pl.col("state").max(),
            )
        )

        return (
            entries,
            None if coords.head(1).collect().is_empty() else coords,
            None if props.head(1).collect().is_empty() else props,
        )

    @staticmethod
    def _exist_cols(frame: pl.LazyFrame, required_cols: Iterable[str]) -> list[str]:
        """Return frame columns that are in the required columns."""
        if not isinstance(required_cols, list):
            required_cols = list(required_cols)

        return [c for c in frame.collect_schema().names() if c in required_cols]

    @staticmethod
    def _add_optional_columns(frame: pl.LazyFrame, optional_cols: list[str]) -> pl.LazyFrame:
        """Add optional columns to the frame if missing, else keep existing values."""
        if missing_cols := [c for c in optional_cols if c not in frame.collect_schema().names()]:
            return frame.with_columns([pl.lit(None).alias(col) for col in missing_cols])

        return frame

    @staticmethod
    def _drop_nulls(frame: pl.LazyFrame, required_cols: list[str]) -> pl.LazyFrame:
        """Drop a row only when all of the required columns are null."""
        return frame.filter(pl.any_horizontal(pl.col(required_cols).is_not_null()))
