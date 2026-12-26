"""Published layers, the per-month manifest, and the staged swap that connects them.

data/raw/...                              untouched source files
data/<layer>/year=YYYY/month=MM/*.parquet published partitions
data/manifest/YYYY-MM.json                state of each month
data/_staging/YYYY-MM/<layer>             unpublished work
"""

import json
import os
import shutil
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from taxi_pipeline.config import Config, Month, refuse_sealed

LAYOUT = 2  # raise when a published column is added, removed or changes meaning
LAYERS = ("trips", "quarantine", "zone_hour")


def partition_dir(cfg: Config, layer: str, month: Month) -> Path:
    return cfg.data_dir / layer / month.partition


def staging_dir(cfg: Config, month: Month) -> Path:
    return cfg.data_dir / "_staging" / str(month)


def manifest_path(cfg: Config, month: Month) -> Path:
    return cfg.data_dir / "manifest" / f"{month}.json"


def load_manifest(cfg: Config, month: Month) -> dict:
    path = manifest_path(cfg, month)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"month": str(month), "published": None, "last_attempt": None}


def save_manifest(cfg: Config, month: Month, manifest: dict) -> None:
    path = manifest_path(cfg, month)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".json.part")
    partial.write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(partial, path)


def is_published(cfg: Config, month: Month) -> bool:
    """False for an older table layout, and while a swap is unfinished: a crash there can mix two runs."""
    manifest = load_manifest(cfg, month)
    return (
        manifest["published"] is not None
        and manifest["published"].get("layout") == LAYOUT
        and manifest["last_attempt"]["status"] != "publishing"
        and all(partition_dir(cfg, layer, month).is_dir() for layer in LAYERS)
    )


def swap_in(cfg: Config, month: Month) -> None:
    """Replace the month's partitions with the staged ones; other months are never touched."""
    staging = staging_dir(cfg, month)
    old = staging / "_replaced"
    for layer in LAYERS:
        target = partition_dir(cfg, layer, month)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            old.mkdir(exist_ok=True)
            os.replace(target, old / layer)
        os.replace(staging / layer, target)


def discard_staging(cfg: Config, month: Month) -> None:
    shutil.rmtree(staging_dir(cfg, month), ignore_errors=True)


def fingerprint(df: DataFrame) -> str:
    """Content hash that ignores row order and file layout but not repeated rows."""
    columns = [F.col(c) for c in sorted(df.columns)]
    row = df.agg(
        F.count("*").alias("n"),
        F.sum(F.xxhash64(*columns).cast("decimal(38,0)")).alias("a"),
        F.sum(F.xxhash64(F.lit(1), *columns).cast("decimal(38,0)")).alias("b"),
    ).first()
    return f"{row['n']}:{row['a'] or 0}:{row['b'] or 0}"


def read_layer(spark: SparkSession, cfg: Config, layer: str, months: list[Month]) -> DataFrame:
    """Read published months only. An unpublished month is an error, not an empty result."""
    refuse_sealed(cfg, months)
    absent = [str(m) for m in months if not is_published(cfg, m)]
    if absent:
        raise LookupError(f"Months not published: {absent}")
    df = spark.read.parquet(str(cfg.data_dir / layer))
    wanted = [m.year * 100 + m.month for m in months]
    return df.where((F.col("year") * 100 + F.col("month")).isin(wanted))
