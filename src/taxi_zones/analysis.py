"""Run every clustering of the study and save its labels. `report.py` turns them into tables and charts."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pyspark.sql import SparkSession

from taxi_pipeline import storage
from taxi_pipeline.config import Config, Month, month_range
from taxi_zones.clustering import SEEDS, Run, run_kmeans, standardise
from taxi_zones.profiles import HourlyTotals, combined_profile, hourly_totals, split_profile

KS = range(2, 9)
SECOND_SEEDS = tuple(range(21, 41))
SEASONS = ("winter", "spring", "summer", "autumn")
# How a period's profiles become the points that K-Means sees.
METHODS = {
    "combined": lambda t: standardise(combined_profile(t)),  # all days together
    "split": lambda t: standardise(split_profile(t)),  # working days and weekends, every hour weighted the same
    "split-root": lambda t: np.sqrt(split_profile(t)),  # Hellinger distance: near-empty hours are not inflated
}


def season_of(month: Month) -> str:
    """December belongs to the winter of the following year."""
    return f"{month.year + month.month // 12} {SEASONS[month.month % 12 // 3]}"


def periods(months: list[Month]) -> dict[str, list[str]]:
    """Each month, and each season with the months that are available for it."""
    result = {str(m): [str(m)] for m in months}
    for m in months:
        result.setdefault(season_of(m), []).append(str(m))
    return result


def save_totals(totals: HourlyTotals, path: Path) -> None:
    np.savez_compressed(path, months=totals.months, zones=totals.zones, pickups=totals.pickups, days=totals.days)


def load_totals(path: Path) -> HourlyTotals:
    saved = np.load(path)
    return HourlyTotals(saved["months"].tolist(), [int(z) for z in saved["zones"]], saved["pickups"], saved["days"])


def as_rows(method: str, period: str, runs: list[Run]) -> list[dict]:
    return [
        {
            "method": method,
            "period": period,
            "k": r.k,
            "seed": r.seed,
            "cost": r.cost,
            "silhouette": r.silhouette,
            "labels": "".join(map(str, r.labels)),  # one digit per zone, in the rank order of the zones
        }
        for r in runs
    ]


def analyse(spark: SparkSession, cfg: Config, last: Month, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    chosen = json.loads((cfg.data_dir / "modeling_zones.json").read_text(encoding="utf-8"))["zones"]
    months = month_range(cfg.zone_window[0], last)
    zone_hour = storage.read_layer(spark, cfg, "zone_hour", months).cache()
    totals = hourly_totals(zone_hour, [z["zone_id"] for z in chosen], "adjusted_pickup_count", "is_repeated_hour")
    save_totals(totals, out / "hourly_totals.npz")

    rows = []
    window = [str(m) for m in month_range(*cfg.zone_window)]
    for method, prepare in METHODS.items():
        started = time.perf_counter()
        points = prepare(totals.window(window))
        rows += as_rows(method, "reference", run_kmeans(spark, points, KS))
        rows += as_rows(method, "reference-second-seeds", run_kmeans(spark, points, KS, SECOND_SEEDS))
        for period, members in periods(months).items():
            points = prepare(totals.window(members))
            rows += as_rows(method, period, run_kmeans(spark, points, KS, SEEDS, silhouette=False))
        print(f"{method}: {time.perf_counter() - started:.0f} s", flush=True)
    pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
