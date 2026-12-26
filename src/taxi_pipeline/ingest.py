"""Stage 1: obtain an immutable raw file and describe it independently of Spark."""

import hashlib
import os
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq

from taxi_pipeline.config import Config, Month


@dataclass(frozen=True)
class RawFile:
    path: Path
    origin: str
    sha256: str
    size_bytes: int


def sha256_of(path: Path) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fetch(target: Path, url: str, local_file: Path | None = None, refresh: bool = False) -> RawFile:
    """Return `target`, creating it from `local_file` or `url` if needed.

    An existing raw file is reused. With `refresh` (or a local file) the new copy is compared by hash; if the
    publisher changed the file, the old version is kept beside the new one as `<name>.<hash>`.
    """
    origin_note = target.with_name(target.name + ".origin")
    if target.exists() and not refresh and local_file is None:
        origin = origin_note.read_text(encoding="utf-8") if origin_note.exists() else url
        return RawFile(target, origin, sha256_of(target), target.stat().st_size)

    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    if local_file is not None:
        shutil.copyfile(local_file, partial)
        origin = f"local file {Path(local_file).name}, expected from {url}"
    else:
        _download(url, partial)
        origin = url

    new_hash = sha256_of(partial)
    if target.exists():
        old_hash = sha256_of(target)
        if old_hash == new_hash:
            partial.unlink()
            return RawFile(target, origin, new_hash, target.stat().st_size)
        os.replace(target, target.with_name(f"{target.name}.{old_hash[:12]}"))
    os.replace(partial, target)
    origin_note.write_text(origin, encoding="utf-8")
    return RawFile(target, origin, new_hash, target.stat().st_size)


def _download(url: str, partial: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; python-urllib)"})
    with urllib.request.urlopen(request, timeout=60) as response, open(partial, "wb") as out:
        shutil.copyfileobj(response, out, 1 << 20)
        expected = response.headers.get("Content-Length")
    if expected is not None and partial.stat().st_size != int(expected):
        raise OSError(f"Incomplete download of {url}: {partial.stat().st_size} of {expected} bytes")


def fetch_trips(cfg: Config, month: Month, local_file: Path | None = None, refresh: bool = False) -> RawFile:
    name = f"yellow_tripdata_{month}.parquet"
    return fetch(cfg.data_dir / "raw" / "yellow" / name, cfg.trip_url.format(month=month), local_file, refresh)


def fetch_lookup(cfg: Config, local_file: Path | None = None, refresh: bool = False) -> RawFile:
    return fetch(cfg.data_dir / "raw" / "taxi_zone_lookup.csv", cfg.lookup_url, local_file, refresh)


def parquet_footer(path: Path) -> tuple[int, dict[str, str]]:
    """Row count and column types from the file footer, read without Spark."""
    parquet = pq.ParquetFile(path)
    return parquet.metadata.num_rows, {field.name: str(field.type) for field in parquet.schema_arrow}
