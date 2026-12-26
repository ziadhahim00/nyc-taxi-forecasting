"""Small fake TLC files with known defects. Never mixed with real data."""

import csv
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from taxi_pipeline.config import Month
from taxi_pipeline.dst import dst_hours

ZONE_IDS = list(range(1, 266))


def write_lookup(path: Path) -> Path:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["LocationID", "Borough", "Zone", "service_zone"])
        writer.writerows([z, "Test", f"Zone {z}", "Test"] for z in ZONE_IDS)
    return path


def good_trips(month: Month, zones=(132, 161, 237), seed=0, extra=2000) -> pd.DataFrame:
    """At least one trip in every existing hour, so no hour looks like a source gap."""
    rng = np.random.default_rng(seed)
    nonexistent, _ = dst_hours(month, "America/New_York")
    hours = [datetime(d.year, d.month, d.day, h) for d in month.days for h in range(24) if (d, h) not in nonexistent]
    chosen = hours + [hours[i] for i in rng.integers(0, len(hours), extra)]
    return pd.DataFrame(
        {
            "tpep_pickup_datetime": [
                t + timedelta(seconds=int(s)) for t, s in zip(chosen, rng.integers(0, 3600, len(chosen)), strict=True)
            ],
            "PULocationID": rng.choice(zones, len(chosen)).astype(float),
        }
    )


def with_rows(trips: pd.DataFrame, rows: list[tuple]) -> pd.DataFrame:
    extra = pd.DataFrame(rows, columns=["tpep_pickup_datetime", "PULocationID"])
    extra["tpep_pickup_datetime"] = pd.to_datetime(extra["tpep_pickup_datetime"], format="ISO8601")
    extra["PULocationID"] = extra["PULocationID"].astype(float)
    return pd.concat([trips, extra], ignore_index=True)


def full_rows(trips: pd.DataFrame) -> pd.DataFrame:
    """Fill the columns the reversal rule reads. Each trip gets its own fare, so none pair up by accident."""
    trips = trips.reset_index(drop=True).copy()
    defaults = {
        "VendorID": 2,
        "tpep_dropoff_datetime": trips["tpep_pickup_datetime"] + pd.Timedelta(minutes=10),
        "trip_distance": 1.5,
        "fare_amount": 5 + trips.index / 100,
    }
    for name, values in defaults.items():
        if name not in trips:
            trips[name] = values
        else:
            trips[name] = trips[name].where(trips[name].notna(), values)
    if "total_amount" not in trips:
        trips["total_amount"] = float("nan")
    trips["total_amount"] = trips["total_amount"].fillna(trips["fare_amount"] * 1.2)
    return trips


def reversal_of(trips: pd.DataFrame, row: int, **changes) -> dict:
    """The mirrored negative record of an existing row, with optional differences."""
    source = full_rows(trips).loc[row]
    mirrored = source.to_dict() | {"fare_amount": -source.fare_amount, "total_amount": -source.total_amount}
    return mirrored | changes


def write_trips(path: Path, trips: pd.DataFrame, zone_type=None, pickup_type=None, extra_columns=None) -> Path:
    trips = full_rows(trips)
    if zone_type is None:
        zone_type = pa.float64()
    zones = pa.array([None if pd.isna(z) else z for z in trips["PULocationID"]], pa.float64()).cast(zone_type)
    clock = pickup_type or pa.timestamp("us")

    def stamps(name):
        return pa.array([None if pd.isna(t) else t.to_pydatetime() for t in trips[name]], clock)

    columns = {
        "VendorID": pa.array(trips["VendorID"].astype(int)),
        "tpep_pickup_datetime": stamps("tpep_pickup_datetime"),
        "tpep_dropoff_datetime": stamps("tpep_dropoff_datetime"),
        "PULocationID": zones,
        "trip_distance": pa.array(trips["trip_distance"].astype(float)),
        "fare_amount": pa.array(trips["fare_amount"].astype(float)),
        "total_amount": pa.array(trips["total_amount"].astype(float)),
    }
    pq.write_table(pa.table(columns | (extra_columns or {})), path)
    return path
