"""Owner acceptance criteria, on synthetic months run through the real pipeline."""

from dataclasses import replace
from datetime import date, datetime

import pandas as pd
import pyarrow as pa
import pytest
from synthetic import ZONE_IDS, good_trips, with_rows

from taxi_pipeline import ingest, storage
from taxi_pipeline.config import Month
from taxi_pipeline.quality import QualityError

JAN = Month(2024, 1)


def rows(spark, cfg, layer, month):
    return pd.DataFrame([r.asDict() for r in storage.read_layer(spark, cfg, layer, [month]).collect()])


def cell(grid, zone, day, hour):
    match = grid[(grid.zone_id == zone) & (grid.pickup_date == day) & (grid.pickup_hour == hour)]
    assert len(match) == 1
    row = match.iloc[0]
    return (None if pd.isna(row.adjusted_pickup_count) else int(row.adjusted_pickup_count)), row.hour_status


def test_every_row_gets_its_first_reason_and_counts_reconcile(spark, cfg, process):
    base = good_trips(JAN)
    bad = [
        (None, 132, "missing_timestamp"),
        (None, 264, "missing_timestamp"),
        ("2023-12-31 23:59:59.999999", 132, "outside_month"),
        ("2024-02-01 00:00:00", 264, "outside_month"),
        ("2024-01-05 10:00:00", None, "invalid_zone_id"),
        ("2024-01-05 10:00:00", 999, "invalid_zone_id"),
        ("2024-01-05 10:00:00", 12.5, "invalid_zone_id"),
        ("2024-01-05 10:00:00", 264, "excluded_zone"),
        ("2024-01-05 10:00:00", 265, "excluded_zone"),
    ]
    good = [("2024-01-01 00:00:00", 1), ("2024-01-31 23:59:59.999999", 1)]
    metrics = process(JAN, with_rows(base, [r[:2] for r in bad] + good))["published"]["metrics"]

    assert metrics["source_rows"] == len(base) + 11
    assert metrics["accepted_rows"] == len(base) + 2
    assert metrics["rejected_rows"] == 9
    # Traceable: each rejected row points at its position in the source file.
    quarantine = rows(spark, cfg, "quarantine", JAN).sort_values("source_row")
    assert list(quarantine.source_row) == list(range(len(base), len(base) + 9))
    assert list(quarantine.reject_reason) == [r[2] for r in bad]
    grid = rows(spark, cfg, "zone_hour", JAN)
    assert cell(grid, 1, date(2024, 1, 1), 0) == (1, "active")
    assert cell(grid, 1, date(2024, 1, 31), 23) == (1, "active")


def test_grid_matches_an_independent_pandas_count(spark, cfg, process):
    trips = good_trips(JAN, zones=(4, 132, 161, 237), extra=6000)
    process(JAN, trips, zone_type=pa.int32())
    grid = rows(spark, cfg, "zone_hour", JAN)
    assert len(grid) == 263 * 31 * 24
    assert not grid.duplicated(["zone_id", "pickup_date", "pickup_hour"]).any()
    assert set(grid.zone_id) == set(ZONE_IDS) - {264, 265}
    stamp = trips.tpep_pickup_datetime
    expected = trips.groupby([trips.PULocationID.astype(int), stamp.dt.date, stamp.dt.hour]).size()
    active = grid[grid.raw_pickup_count > 0].set_index(["zone_id", "pickup_date", "pickup_hour"]).raw_pickup_count
    assert active.astype(int).to_dict() == expected.to_dict()


def test_repeated_trips_are_kept(spark, cfg, process):
    metrics = process(JAN, with_rows(good_trips(JAN), [("2024-01-15 08:05:00", 50)] * 3))["published"]["metrics"]
    assert cell(rows(spark, cfg, "zone_hour", JAN), 50, date(2024, 1, 15), 8) == (3, "active")
    assert metrics["repeated_trip_rows_kept"] >= 2


def test_zero_activity_differs_from_missing_data(spark, cfg, process):
    trips = good_trips(JAN)
    in_gap = trips.tpep_pickup_datetime.between("2024-01-09 04:00:00", "2024-01-09 04:59:59.999999")
    manifest = process(JAN, trips[~in_gap])
    grid = rows(spark, cfg, "zone_hour", JAN)
    assert cell(grid, 50, date(2024, 1, 9), 3) == (0, "zero")
    assert cell(grid, 50, date(2024, 1, 9), 4) == (None, "source_gap")
    assert manifest["published"]["metrics"]["source_gap_hours"] == 1
    assert [c["name"] for c in manifest["last_attempt"]["checks"] if not c["passed"]] == ["no_source_gap_hours"]
    with pytest.raises(LookupError):
        storage.read_layer(spark, cfg, "zone_hour", [JAN, Month(2024, 2)])


def test_missing_day_blocks_until_reviewed(spark, cfg, process):
    trips = good_trips(JAN)
    trips = trips[trips.tpep_pickup_datetime.dt.day != 17]
    with pytest.raises(QualityError, match="2024-01-17"):
        process(JAN, trips)
    assert not storage.is_published(cfg, JAN)
    assert storage.load_manifest(cfg, JAN)["last_attempt"]["status"] == "failed"
    process(JAN, trips, replace(cfg, accepted_missing_days=("2024-01-17",)))
    assert cell(rows(spark, cfg, "zone_hour", JAN), 132, date(2024, 1, 17), 12) == (None, "source_gap")


def test_spring_clock_change(spark, cfg, process):
    march = Month(2024, 3)
    trips = with_rows(
        good_trips(march), [("2024-03-10 01:59:59", 9), ("2024-03-10 02:30:00", 9), ("2024-03-10 03:00:00", 9)]
    )
    manifest = process(march, trips)
    grid = rows(spark, cfg, "zone_hour", march)
    # Recorded hours are not shifted, the skipped hour is unknown, and its trip is quarantined.
    assert cell(grid, 9, date(2024, 3, 10), 1) == (1, "active")
    assert cell(grid, 9, date(2024, 3, 10), 2) == (None, "nonexistent_local_hour")
    assert cell(grid, 9, date(2024, 3, 10), 3) == (1, "active")
    assert manifest["published"]["metrics"]["rejected_by_reason"]["nonexistent_local_time"] == 1
    assert manifest["published"]["nonexistent_hours"] == ["2024-03-10 02:00"]
    trip = rows(spark, cfg, "quarantine", march).iloc[0]
    assert trip.pickup_ts == datetime(2024, 3, 10, 2, 30)


def test_autumn_clock_change_is_flagged(spark, cfg, process):
    november = Month(2024, 11)
    process(november, with_rows(good_trips(november), [("2024-11-03 01:10:00", 9), ("2024-11-03 01:10:00", 9)]))
    grid = rows(spark, cfg, "zone_hour", november)
    assert cell(grid, 9, date(2024, 11, 3), 1) == (2, "active")
    flagged = grid[grid.is_repeated_hour]
    assert set(zip(flagged.pickup_date, flagged.pickup_hour, strict=True)) == {(date(2024, 11, 3), 1)}


def test_session_time_zone_does_not_change_the_result(spark, cfg, process):
    trips = good_trips(Month(2024, 3))
    first = process(Month(2024, 3), trips)["published"]["fingerprints"]
    spark.conf.set("spark.sql.session.timeZone", "America/New_York")
    try:
        assert process(Month(2024, 3), trips, force=True)["published"]["fingerprints"] == first
    finally:
        spark.conf.set("spark.sql.session.timeZone", "UTC")


def test_rerun_is_skipped_and_forced_rerun_is_identical(cfg, process):
    trips = good_trips(JAN)
    first = process(JAN, trips)
    files = {p: p.stat().st_mtime_ns for p in cfg.data_dir.rglob("*.parquet")}
    second = process(JAN, trips)
    assert second["skipped"] and second["published"] == first["published"]
    assert {p: p.stat().st_mtime_ns for p in cfg.data_dir.rglob("*.parquet")} == files
    forced = process(JAN, trips, force=True)
    assert not forced["skipped"]
    assert forced["published"]["fingerprints"] == first["published"]["fingerprints"]
    assert forced["published"]["metrics"] == first["published"]["metrics"]


def test_adding_and_replacing_a_month_leaves_others_alone(spark, cfg, process):
    february = Month(2024, 2)
    process(JAN, good_trips(JAN))
    january_files = {p: p.read_bytes() for p in (cfg.data_dir / "zone_hour").rglob("*.parquet")}
    process(february, good_trips(february))
    updated = process(february, good_trips(february, extra=2500))
    assert updated["published"]["metrics"]["accepted_rows"] == 29 * 24 + 2500
    assert all(p.read_bytes() == content for p, content in january_files.items())
    both = storage.read_layer(spark, cfg, "zone_hour", [JAN, february])
    assert both.count() == 263 * 24 * (31 + 29)


def test_failed_update_keeps_the_published_version(spark, cfg, process):
    trips = good_trips(JAN)
    first = process(JAN, trips)
    with pytest.raises(QualityError):
        process(JAN, trips[trips.tpep_pickup_datetime.dt.day != 17])
    assert storage.is_published(cfg, JAN)
    assert storage.load_manifest(cfg, JAN)["published"] == first["published"]
    assert (
        storage.fingerprint(storage.read_layer(spark, cfg, "zone_hour", [JAN]).drop("year", "month"))
        == first["published"]["fingerprints"]["zone_hour"]
    )


def test_crash_during_swap_is_detected_and_repaired(spark, cfg, process, monkeypatch):
    trips = good_trips(JAN)
    first = process(JAN, trips)
    real_replace, calls = storage.os.replace, []

    def crash_midway(source, target):
        if "_staging" in str(source) and "_staging" not in str(target):
            calls.append(source)
            if len(calls) == 2:
                raise KeyboardInterrupt
        return real_replace(source, target)

    monkeypatch.setattr(storage.os, "replace", crash_midway)
    with pytest.raises(KeyboardInterrupt):
        process(JAN, trips, force=True)
    monkeypatch.undo()
    with pytest.raises(LookupError):
        storage.read_layer(spark, cfg, "zone_hour", [JAN])
    repaired = process(JAN, trips)
    assert not repaired["skipped"]
    assert repaired["published"]["fingerprints"] == first["published"]["fingerprints"]


def test_raw_file_is_unchanged_by_processing(cfg, process, tmp_path):
    manifest = process(JAN, good_trips(JAN))
    raw = cfg.data_dir / "raw/yellow/yellow_tripdata_2024-01.parquet"
    expected = manifest["published"]["sources"]["trips"]["sha256"]
    assert ingest.sha256_of(raw) == expected == ingest.sha256_of(tmp_path / "source.parquet")
