"""Suspected reversals: strict one-to-one links, nothing deleted, raw counts untouched."""

import pandas as pd
import pyarrow as pa
import pytest
from synthetic import full_rows, good_trips, reversal_of, write_lookup, write_trips

from taxi_pipeline import storage
from taxi_pipeline.config import Month
from taxi_pipeline.pipeline import run_month

JAN = Month(2024, 1)


@pytest.fixture
def outcome(spark, cfg, process):
    """Process trips plus extra records; return metrics, links and the counts of one zone-hour."""

    def run(base, extra):
        manifest = process(JAN, pd.concat([full_rows(base), pd.DataFrame(extra)], ignore_index=True))
        trips = storage.read_layer(spark, cfg, "trips", [JAN]).where("reversal_of_row is not null").collect()
        first = base.tpep_pickup_datetime.iloc[0]
        cell = (
            storage.read_layer(spark, cfg, "zone_hour", [JAN])
            .where(f"zone_id = {int(base.PULocationID.iloc[0])} and pickup_hour = {first.hour}")
            .where(f"pickup_date = date'{first.date()}'")
            .first()
        )
        counts = (cell.raw_pickup_count, cell.suspected_reversal_count, cell.adjusted_pickup_count)
        return manifest["published"]["metrics"], {r.source_row: r.reversal_of_row for r in trips}, counts

    return run


@pytest.fixture
def base():
    trips = good_trips(JAN, extra=0)
    trips.loc[0, "PULocationID"] = 50.0  # alone in its zone-hour, so its counts are exactly known
    return trips


def test_mirrored_record_is_linked_and_still_counted_as_raw(base, outcome):
    n = len(base)
    metrics, links, counts = outcome(base, [reversal_of(base, 0)])
    assert links == {n: 0}
    assert counts == (2, 1, 1)
    assert metrics["accepted_rows"] == n + 1 and metrics["rejected_rows"] == 0
    assert metrics["suspected_reversals"] == 1 and metrics["adjusted_pickups"] == n


def test_different_dropoff_zone_does_not_matter_but_every_key_field_does(base, outcome):
    second = pd.Timedelta(seconds=1)
    near_misses = [
        reversal_of(base, 0, VendorID=1),
        reversal_of(base, 0, tpep_pickup_datetime=base.tpep_pickup_datetime[0] + second),
        reversal_of(base, 0, tpep_dropoff_datetime=base.tpep_pickup_datetime[0] + second),
        reversal_of(base, 0, PULocationID=51.0),
        reversal_of(base, 0, trip_distance=1.51),
        reversal_of(base, 0, fare_amount=-5.01),
        reversal_of(base, 0, total_amount=6.0),  # negative fare with a positive total
    ]
    metrics, links, _ = outcome(base, near_misses)
    assert links == {}
    assert metrics["adjusted_pickups"] == metrics["accepted_rows"] == len(base) + len(near_misses)


def test_negative_record_without_a_trip_is_kept_as_a_pickup(base, outcome):
    base = full_rows(base)
    base.loc[0, ["fare_amount", "total_amount"]] = [-9.0, -10.0]
    _, links, counts = outcome(base, [])
    assert links == {} and counts == (1, 0, 1)


@pytest.mark.parametrize(
    ("originals", "reversals", "counts"),
    [(1, 2, (3, 1, 2)), (2, 1, (3, 1, 2)), (2, 2, (4, 2, 2))],
)
def test_pairing_is_one_to_one(base, outcome, originals, reversals, counts):
    trip = full_rows(base).loc[0].to_dict()
    extra = [trip] * (originals - 1) + [reversal_of(base, 0)] * reversals
    _, links, observed = outcome(base, extra)
    assert observed == counts
    assert len(set(links.values())) == len(links) == counts[1]


def test_reversal_written_before_its_trip_is_linked(base, outcome):
    # In the real files the reversal usually precedes the trip.
    trip = full_rows(base).loc[0].to_dict()
    first = full_rows(base)
    first.loc[0, ["fare_amount", "total_amount"]] *= -1
    _, links, counts = outcome(first, [trip])
    assert links == {0: len(base)} and counts == (2, 1, 1)


def test_new_source_columns_do_not_change_the_result(spark, cfg, process, tmp_path):
    trips = good_trips(JAN)
    before = process(JAN, trips)["published"]["fingerprints"]
    drifted = write_trips(
        tmp_path / "drift.parquet",
        trips,
        zone_type=pa.int64(),
        extra_columns={
            "cbd_congestion_fee": pa.array([0.75] * len(trips)),
            "request_source": pa.array(["x"] * len(trips)),
        },
    )
    after = run_month(spark, cfg, JAN, drifted, write_lookup(tmp_path / "lookup.csv"))
    assert not after["skipped"]
    assert after["published"]["fingerprints"] == before
    assert after["published"]["source_schema"]["cbd_congestion_fee"] == "double"
