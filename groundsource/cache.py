"""Download and cache management for the Groundsource dataset."""

import os
import sys
import urllib.request
from pathlib import Path

ZENODO_URL = "https://zenodo.org/records/18647054/files/groundsource_2026.parquet?download=1"
PARQUET_FILENAME = "groundsource_2026.parquet"
ENRICHED_FILENAME = "groundsource_enriched.parquet"


def get_cache_dir() -> Path:
    """Return platform-appropriate cache directory."""
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    cache_dir = base / "groundsource"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def get_raw_parquet_path() -> Path:
    return get_cache_dir() / PARQUET_FILENAME


def get_enriched_parquet_path() -> Path:
    return get_cache_dir() / ENRICHED_FILENAME


def download_parquet(force: bool = False) -> Path:
    """Download the raw Parquet from Zenodo if not already cached."""
    path = get_raw_parquet_path()
    if path.exists() and not force:
        return path

    print(f"Downloading Groundsource dataset ({PARQUET_FILENAME})...")
    print(f"Source: {ZENODO_URL}")
    print(f"Destination: {path}")

    def _progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            pct = min(100, downloaded * 100 / total_size)
            mb = downloaded / (1024 * 1024)
            total_mb = total_size / (1024 * 1024)
            sys.stdout.write(f"\r  {mb:.0f}/{total_mb:.0f} MB ({pct:.1f}%)")
            sys.stdout.flush()

    urllib.request.urlretrieve(ZENODO_URL, str(path), reporthook=_progress)
    print("\n  Download complete.")
    return path


def load_from_local(path: str) -> Path:
    """Use a local Parquet file instead of downloading."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Local parquet not found: {path}")
    return p
