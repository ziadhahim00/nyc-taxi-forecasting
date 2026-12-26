"""Logic that does not need Spark."""

from datetime import date
from pathlib import Path

import pytest
from synthetic import good_trips, write_trips

from taxi_pipeline import ingest, schema, storage
from taxi_pipeline.cli import main
from taxi_pipeline.config import Month, SealedMonthError, month_range, refuse_sealed
from taxi_pipeline.dst import dst_hours
from taxi_pipeline.pipeline import run_month

CONFIG = Path(__file__).parent.parent / "configs/pipeline.toml"


def test_month_bounds():
    assert Month.parse("2024-12").end == date(2025, 1, 1)
    assert len(Month.parse("2024-02").days) == 29
    assert Month.parse("2024-01").partition == "year=2024/month=01"


@pytest.mark.parametrize("text", ["2024-13", "2024-1", "24-01", "2024-01-01", "../2024-01"])
def test_month_rejects_bad_text(text):
    with pytest.raises(ValueError):
        Month.parse(text)


@pytest.mark.parametrize(
    ("month", "nonexistent", "repeated"),
    [
        ("2024-01", set(), set()),
        ("2024-03", {(date(2024, 3, 10), 2)}, set()),
        ("2024-11", set(), {(date(2024, 11, 3), 1)}),
        ("2026-03", {(date(2026, 3, 8), 2)}, set()),
    ],
)
def test_dst_hours(month, nonexistent, repeated):
    assert dst_hours(Month.parse(month), "America/New_York") == (nonexistent, repeated)


GOOD_SCHEMA = {
    "VendorID": "int32",
    "tpep_pickup_datetime": "timestamp[us]",
    "tpep_dropoff_datetime": "timestamp[us]",
    "PULocationID": "int32",
    "trip_distance": "double",
    "fare_amount": "double",
    "total_amount": "double",
}


@pytest.mark.parametrize("missing", list(GOOD_SCHEMA))
def test_schema_contract_needs_every_consumed_column(missing):
    with pytest.raises(schema.SchemaError, match=missing):
        schema.validate_trip_schema({k: v for k, v in GOOD_SCHEMA.items() if k != missing})


@pytest.mark.parametrize(
    "change",
    [
        {"tpep_pickup_datetime": "string"},
        {"tpep_pickup_datetime": "timestamp[us, tz=UTC]"},
        {"PULocationID": "string"},
        {"fare_amount": "string"},
    ],
)
def test_schema_contract_rejects_retyped_columns(change):
    with pytest.raises(schema.SchemaError):
        schema.validate_trip_schema(GOOD_SCHEMA | change)


def test_schema_contract_allows_known_drift():
    schema.validate_trip_schema(
        GOOD_SCHEMA | {"PULocationID": "int64", "cbd_congestion_fee": "double", "request_source": "large_string"}
    )


def test_month_range_crosses_years():
    months = month_range(Month(2024, 11), Month(2025, 2))
    assert [str(m) for m in months] == ["2024-11", "2024-12", "2025-01", "2025-02"]


def test_final_test_period_is_sealed(cfg, capsys, monkeypatch):
    monkeypatch.setattr("urllib.request.urlopen", lambda *_, **__: pytest.fail("a sealed month was requested"))
    for text in ("2026-07", "2026-08", "2026-09", "2026-10"):
        with pytest.raises(SealedMonthError):
            run_month(None, cfg, Month.parse(text))
        with pytest.raises(SealedMonthError):
            storage.read_layer(None, cfg, "zone_hour", [Month(2026, 6), Month.parse(text)])
    config = cfg.root / "configs/pipeline.toml"
    config.parent.mkdir()
    config.write_text(CONFIG.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(SystemExit):
        main(["--config", str(config), "run", "--month", "2026-05", "--through", "2026-07"])
    assert "sealed" in capsys.readouterr().err
    refuse_sealed(cfg, [Month(2026, 6), Month(2026, 11)])


@pytest.mark.parametrize("ids", [["1", "1"], ["1", "x"], []])
def test_lookup_rejects_bad_ids(tmp_path, ids):
    path = tmp_path / "lookup.csv"
    path.write_text("LocationID,Borough,Zone\n" + "".join(f"{i},B,Z\n" for i in ids))
    with pytest.raises(schema.SchemaError):
        schema.load_zone_ids(path)


def test_raw_file_is_copied_reused_and_versioned(cfg, tmp_path):
    month = Month(2024, 1)
    source = write_trips(tmp_path / "a.parquet", good_trips(month, extra=0))
    before = source.read_bytes()
    first = ingest.fetch_trips(cfg, month, source)
    assert source.read_bytes() == before
    assert ingest.fetch_trips(cfg, month) == first

    changed = write_trips(tmp_path / "b.parquet", good_trips(month, extra=5))
    second = ingest.fetch_trips(cfg, month, changed)
    assert second.sha256 != first.sha256
    kept = Path(f"{first.path}.{first.sha256[:12]}")
    assert ingest.sha256_of(kept) == first.sha256


def test_incomplete_download_never_becomes_a_raw_file(cfg, monkeypatch):
    class Response:
        headers = {"Content-Length": "100"}
        chunks = [b"short", b""]

        def read(self, _):
            return self.chunks.pop(0)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

    monkeypatch.setattr("urllib.request.urlopen", lambda *_, **__: Response())
    with pytest.raises(OSError, match="Incomplete"):
        ingest.fetch_trips(cfg, Month(2024, 1))
    assert not list(cfg.data_dir.rglob("*.parquet"))
