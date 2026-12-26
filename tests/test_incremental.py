"""Several months: any build order gives the same data, and a change reaches only what depends on it."""

import json
from dataclasses import replace

import pytest
from synthetic import good_trips, write_lookup, write_trips

from taxi_pipeline import storage, zones
from taxi_pipeline.cli import main
from taxi_pipeline.config import Month, month_range
from taxi_pipeline.pipeline import run_month

MONTHS = month_range(Month(2024, 1), Month(2024, 3))


@pytest.fixture
def build(spark, tmp_path):
    lookup = write_lookup(tmp_path / "lookup.csv")

    def run(cfg, month, extra=500, **options):
        trips = good_trips(month, zones=range(1, 41), seed=month.month, extra=extra)
        source = write_trips(tmp_path / f"{month}.parquet", trips)
        return run_month(spark, cfg, month, source, lookup, **options)

    return run


def published(cfg, month):
    return storage.load_manifest(cfg, month)["published"]


def test_incremental_build_equals_full_build(spark, cfg, build):
    full = replace(cfg, data_dir=cfg.data_dir.parent / "full")
    for month in MONTHS:
        build(full, month)
    # Out of order, with a first version of February that is later replaced, and with a repeated run.
    build(cfg, MONTHS[2])
    build(cfg, MONTHS[1], extra=100)
    build(cfg, MONTHS[0])
    build(cfg, MONTHS[1])
    assert build(cfg, MONTHS[0])["skipped"]
    for month in MONTHS:
        assert published(cfg, month)["fingerprints"] == published(full, month)["fingerprints"]
    for layer in storage.LAYERS:
        ours, theirs = (storage.read_layer(spark, c, layer, MONTHS) for c in (cfg, full))
        assert storage.fingerprint(ours) == storage.fingerprint(theirs)
        assert ours.exceptAll(theirs).isEmpty() and theirs.exceptAll(ours).isEmpty()


def test_zone_selection_is_rebuilt_only_when_its_months_change(spark, cfg, build):
    cfg = replace(cfg, zone_window=(MONTHS[0], MONTHS[1]), zone_count=5)
    for month in MONTHS:
        build(cfg, month)
    first = zones.select_modeling_zones(spark, cfg)
    totals = (
        storage.read_layer(spark, cfg, "zone_hour", MONTHS[:2])
        .groupBy("zone_id").sum("adjusted_pickup_count").collect()
    )  # fmt: skip
    expected = sorted(((r[0], r[1]) for r in totals), key=lambda x: (-x[1], x[0]))[:5]
    assert [(z["zone_id"], z["adjusted_pickups"]) for z in first["zones"]] == expected

    build(cfg, MONTHS[2], extra=900)  # later than the window: must not influence or refresh the choice
    assert zones.select_modeling_zones(spark, cfg) == first | {"skipped": True}
    build(cfg, MONTHS[1], extra=900)
    assert not zones.select_modeling_zones(spark, cfg)["skipped"]


def test_zone_selection_needs_every_month_of_its_window(spark, cfg, build):
    cfg = replace(cfg, zone_window=(MONTHS[0], MONTHS[1]))
    build(cfg, MONTHS[0])
    with pytest.raises(LookupError, match="2024-02"):
        zones.select_modeling_zones(spark, cfg)


def test_configured_zone_window_ends_before_validation_and_test(cfg):
    first, last = cfg.zone_window
    assert (str(first), str(last)) == ("2024-01", "2025-12")
    assert last < cfg.holdout[0]


def test_older_table_layout_is_not_served(cfg, build, spark):
    build(cfg, MONTHS[0])
    path = storage.manifest_path(cfg, MONTHS[0])
    manifest = json.loads(path.read_text())
    manifest["published"]["layout"] = storage.LAYOUT - 1
    path.write_text(json.dumps(manifest))
    with pytest.raises(LookupError):
        storage.read_layer(spark, cfg, "zone_hour", MONTHS[:1])
    assert not build(cfg, MONTHS[0])["skipped"]


def test_range_reports_a_failed_month_and_continues(cfg, build, spark, monkeypatch, capsys):
    raw = cfg.data_dir / "raw/yellow"
    for month in MONTHS:
        build(cfg, month)
    (raw / "yellow_tripdata_2024-02.parquet").write_bytes(b"not parquet")
    monkeypatch.setattr("taxi_pipeline.cli.load_config", lambda *_: cfg)
    monkeypatch.setattr("taxi_pipeline.cli.create_spark", lambda _: spark)
    monkeypatch.setattr(type(spark), "stop", lambda _: None)
    before = published(cfg, MONTHS[1])
    assert main(["run", "--month", "2024-01", "--through", "2024-03"]) == 1
    output = capsys.readouterr().out
    assert "2024-01  unchanged" in output and "2024-02  FAILED" in output and "2024-03  unchanged" in output
    assert storage.is_published(cfg, MONTHS[1]) and published(cfg, MONTHS[1]) == before
