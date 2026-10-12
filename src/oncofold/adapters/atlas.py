"""OncoFold atlas adapter."""

from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path
from typing import cast
from urllib.parse import urlparse
from urllib.request import urlretrieve

import polars as pl
import validators
from platformdirs import user_cache_dir

DEFAULT_ATLAS_URL = "https://storage.googleapis.com/oncofold-download/oncofold-atlas-v1.0.tsv.gz"
DEFAULT_ATLAS_CHECKSUM = "SHA256_CHECKSUM"

CACHE_DIR = Path(
    user_cache_dir("oncofold", "yxz", version("py-oncofold"), ensure_exists=True)
).resolve()


def cache_atlas(url: str | None = None, cache_dir: str | Path | None = None) -> Path:
    """Cache the atlas in the cache directory.

    Args:
        url: The URL from which to download the atlas file to cache.
            If None, OncoFold's AllMutations atlas will be cached.
            The atlas file should be a gzipped or unzipped, tab-delimited file.
            Atlas will be replaced if a URL is provided.
        cache_dir: Where to cache the atlas. If None, atlas will be cached
            in the user's cache directory depending on the operating system. Generally,
            cache directory is located at:

            | Linux: ~/.cache/oncofold
            | macOS: ~/Library/Caches/oncofold
            | Windows: %LOCALAPPDATA%/oncofold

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
        atlas = cache_dir / Path(urlparse(url).path).name
        if atlas.exists():
            with open(atlas, "rb") as f:
                if file_digest(f, "sha256").hexdigest() == DEFAULT_ATLAS_CHECKSUM:
                    return atlas
                else:
                    atlas.unlink()
    elif not validators.url(url):
        raise ValueError("Invalid Atlas URL. Please provide a valid URL to the Atlas file.")

    if not cache_dir.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
    local_path, _ = urlretrieve(url, cache_dir / Path(urlparse(url).path).name)

    return Path(local_path)


def load_atlas(atlas: str | Path | None = None) -> pl.LazyFrame:
    """Load OncoFold atlas from a path, a URL or the default download.

    Args:
        atlas: The URL or path to the Atlas file.
            If a URL, atlas will be cached in the cache directory.
            See `cache_atlas` for more details.
            If a path, atlas will be loaded from the provided path.
            If None, the default OncoFold atlas will be loaded.

            Atlas is either a gzipped or unzipped tab delimited file with the following columns:

            | uniprot: UniProt accession
            | gene: Hugo symbol
            | length: Amino acid length (optional)
            | aa_pos: Amino acid position number
            | aa_ref: Reference amino acid (optional)
            | nt_start: Nucleotide start position
            | nt_end: Nucleotide end position
            | background_rate: Background rate (optional)
            | state: Amino acid state for determining region of interest
    """
    if validators.url(atlas) or atlas is None:
        atlas = cache_atlas(cast(str | None, atlas))
    atlas = Path(atlas) if isinstance(atlas, str) else atlas

    return pl.scan_csv(str(atlas), separator="\t")
