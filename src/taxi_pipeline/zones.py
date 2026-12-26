"""The zones used for modelling: a product derived from many months, rebuilt only when one of them changes."""

import json
import os
from datetime import date

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from taxi_pipeline import storage
from taxi_pipeline.config import Config, month_range

COUNT = "adjusted_pickup_count"


def between(df: DataFrame, start: date, end: date) -> DataFrame:
    return df.where((F.col("pickup_date") >= F.lit(start)) & (F.col("pickup_date") < F.lit(end)))


def top_zones(zone_hour: DataFrame, start: date, end: date, n: int, count: str) -> list[tuple[int, int]]:
    """The n busiest zones between two dates (end exclusive); ties go to the smaller zone ID."""
    totals = between(zone_hour, start, end).groupBy("zone_id").agg(F.sum(count).alias("total"))
    return [(r.zone_id, r.total) for r in totals.orderBy(F.desc("total"), "zone_id").limit(n).collect()]


def select_modeling_zones(spark: SparkSession, cfg: Config) -> dict:
    """Rank zones over the configured training window and save the choice with the inputs it came from."""
    first, last = cfg.zone_window
    months = month_range(first, last)
    zone_hour = storage.read_layer(spark, cfg, "zone_hour", months)
    inputs = {str(m): storage.load_manifest(cfg, m)["published"]["fingerprints"]["zone_hour"] for m in months}
    inputs["zone_count"] = cfg.zone_count
    path = cfg.data_dir / "modeling_zones.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["inputs"] == inputs:
            return saved | {"skipped": True}

    ranked = top_zones(zone_hour, first.start, last.end, n=1000, count=COUNT)
    total = sum(n for _, n in ranked)
    chosen = ranked[: cfg.zone_count]
    result = {
        "window": [str(first), str(last)],
        "ranked_by": COUNT,
        "share_of_pickups": round(sum(n for _, n in chosen) / total, 6) if total else None,
        "zones": [{"rank": i, "zone_id": z, "adjusted_pickups": n} for i, (z, n) in enumerate(chosen, 1)],
        "inputs": inputs,
    }
    partial = path.with_suffix(".json.part")
    partial.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    os.replace(partial, path)
    return result | {"skipped": False}
