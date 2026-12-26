"""Stage 2: the contract a source file must meet before any row is read.

Only the consumed columns are constrained. TLC adds, renames and retypes other columns over the years;
those differences are recorded in the manifest but do not stop the pipeline.
"""

import csv
from pathlib import Path

# Timestamps must be zone-less: TLC records New York wall-clock time. A zone-aware column would mean the
# publisher changed the meaning of the field, which needs a person to look at it.
CLOCK = {"timestamp[us]", "timestamp[ms]"}
WHOLE = {"int32", "int64"}
MONEY_OR_MILES = {"double"}
REQUIRED = {
    "tpep_pickup_datetime": CLOCK,
    "PULocationID": WHOLE | {"double", "float"},
    # Used only to recognise reversal records (reversals.py).
    "VendorID": WHOLE,
    "tpep_dropoff_datetime": CLOCK,
    "trip_distance": MONEY_OR_MILES,
    "fare_amount": MONEY_OR_MILES,
    "total_amount": MONEY_OR_MILES,
}


class SchemaError(ValueError):
    pass


def validate_trip_schema(columns: dict[str, str]) -> None:
    for name, allowed in REQUIRED.items():
        if name not in columns:
            raise SchemaError(f"Required column {name!r} is missing. Found: {sorted(columns)}")
        if columns[name] not in allowed:
            raise SchemaError(f"Column {name!r} has type {columns[name]}, expected one of {sorted(allowed)}")


def load_zone_ids(path: Path) -> list[int]:
    """All LocationIDs listed in the lookup, validated as unique integers."""
    with open(path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = {"LocationID", "Borough", "Zone"} - set(reader.fieldnames or [])
        if missing:
            raise SchemaError(f"Zone lookup lacks columns {sorted(missing)}")
        try:
            ids = [int(row["LocationID"]) for row in reader]
        except (TypeError, ValueError) as error:
            raise SchemaError(f"Zone lookup has a non-integer LocationID: {error}") from error
    if not ids or len(ids) != len(set(ids)):
        raise SchemaError("Zone lookup is empty or repeats a LocationID")
    return sorted(ids)
