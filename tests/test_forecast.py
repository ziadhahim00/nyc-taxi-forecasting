"""Forecasting: what a feature may see, how clock changes are handled, and what the metrics mean."""

import json
import math
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest
from pandas.tseries.holiday import USFederalHolidayCalendar
from synthetic import good_trips, reversal_of, with_rows

from taxi_forecast.backtest import backtest
from taxi_forecast.cli import main
from taxi_forecast.features import HISTORY, KEY, TARGET, before, build_features, within
from taxi_forecast.holidays import federal_holidays
from taxi_forecast.metrics import add_improvement, bootstrap_difference, load_predictions, summarise
from taxi_forecast.models import BASELINES, MODELS, Model, _boosted_trees
from taxi_forecast.sensitivity import STRICT, add_strict_count
from taxi_pipeline import storage
from taxi_pipeline.config import Month
from taxi_pipeline.dst import dst_hours

PROJECT = Path(__file__).parent.parent
ZONES = [161, 237]
SCHEMA = "zone_id int, pickup_date date, pickup_hour int, adjusted_pickup_count int, is_repeated_hour boolean"


def value(zone, day, hour):
    """A different, predictable count for every cell."""
    return zone + day.toordinal() % 97 * 24 + hour


def history(spark, start, days, changed_from=None, missing=()):
    """A complete grid; counts on and after `changed_from` are replaced by unrelated numbers."""
    rows = []
    for d in (start + timedelta(i) for i in range(days)):
        nonexistent, repeated = dst_hours(Month(d.year, d.month), "America/New_York")
        for zone in ZONES:
            for hour in range(24):
                count = value(zone, d, hour)
                if changed_from and d >= changed_from:
                    count = 100_000 + count * 7
                if (d, hour) in nonexistent or (d, hour) in missing:
                    count = None
                rows.append((zone, d, hour, count, (d, hour) in repeated))
    return spark.createDataFrame(rows, SCHEMA)


def by_key(df):
    return {(r.zone_id, r.pickup_date, r.pickup_hour): r for r in df.collect()}


def test_history_features_read_the_intended_hours(spark):
    rows = by_key(build_features(history(spark, date(2024, 4, 1), 40), ZONES))
    day = date(2024, 5, 3)
    row = rows[(161, day, 17)]
    weeks = [value(161, day - timedelta(7 * k), 17) for k in (1, 2, 3, 4)]
    assert row.lag_24 == value(161, day - timedelta(1), 17)
    assert row.lag_168 == weeks[0]
    assert row.mean_4w == sum(weeks) / 4
    assert row[TARGET] == value(161, day, 17)
    assert min(k[1] for k in rows) == date(2024, 4, 29)  # the first day with four full weeks behind it
    assert len(rows) == 12 * 24 * len(ZONES)


def test_features_do_not_see_the_forecast_day_or_later(spark):
    start, day = date(2024, 4, 1), date(2024, 5, 6)
    real = by_key(build_features(history(spark, start, 45), ZONES))
    altered = by_key(build_features(history(spark, start, 45, changed_from=day), ZONES))
    columns = [c for c in real[(161, day, 0)].asDict() if c != TARGET]
    for key, row in real.items():
        if key[1] <= day:
            assert [row[c] for c in columns] == [altered[key][c] for c in columns]
    # The change is large enough to be noticed: it reaches the target at once and the lags one day later.
    assert altered[(161, day, 9)][TARGET] != real[(161, day, 9)][TARGET]
    assert altered[(161, day + timedelta(1), 9)].lag_24 != real[(161, day + timedelta(1), 9)].lag_24


def test_spring_clock_change(spark):
    rows = by_key(build_features(history(spark, date(2024, 2, 1), 80), ZONES))
    change = date(2024, 3, 10)
    assert (161, change, 2) not in rows  # no such hour, so nothing to forecast
    assert (161, change, 3) in rows
    next_day = rows[(161, change + timedelta(1), 2)]
    assert next_day.lag_24 == next_day.lag_168 == value(161, change - timedelta(6), 2)
    next_week = rows[(161, change + timedelta(7), 2)]
    earlier = [value(161, change - timedelta(7 * k), 2) for k in (1, 2, 3)]
    assert next_week.lag_168 == next_week.mean_4w == pytest.approx(sum(earlier) / 3)


def test_repeated_autumn_hour_is_not_a_target_and_counts_half_as_history(spark):
    rows = by_key(build_features(history(spark, date(2024, 10, 1), 50), ZONES))
    change = date(2024, 11, 3)
    assert (161, change, 1) not in rows
    assert (161, change, 0) in rows and (161, change, 2) in rows
    assert rows[(161, change + timedelta(1), 1)].lag_24 == value(161, change, 1) / 2
    assert rows[(161, change + timedelta(7), 1)].lag_168 == value(161, change, 1) / 2


def test_lost_source_hour_is_neither_zero_nor_a_target(spark):
    day = date(2024, 5, 3)
    rows = by_key(build_features(history(spark, date(2024, 4, 1), 45, missing={(day, 8)}), ZONES))
    assert (161, day, 8) not in rows
    assert rows[(161, day + timedelta(1), 8)].lag_24 == rows[(161, day + timedelta(1), 8)].lag_168 > 0
    assert all(row[c] is not None for row in rows.values() for c in HISTORY)


def test_calendar_columns(spark):
    rows = by_key(build_features(history(spark, date(2024, 5, 1), 70), ZONES))
    july4, saturday = rows[(161, date(2024, 7, 4), 0)], rows[(161, date(2024, 6, 1), 0)]
    assert (july4.is_holiday, july4.is_weekend, july4.day_of_week, july4.month, july4.season) == (1, 0, 3, 7, 2)
    assert (saturday.is_holiday, saturday.is_weekend, saturday.day_of_week) == (0, 1, 5)


def test_holidays_match_an_independent_calendar():
    for year in range(2022, 2031):
        observed = {d.date() for d in USFederalHolidayCalendar().holidays(f"{year}-01-01", f"{year}-12-31")}
        ours = federal_holidays(year)
        assert observed <= ours
        assert {d for d in ours - observed} <= {d for d in ours if d.weekday() >= 5}  # actual weekend dates


def test_training_rows_end_before_the_origin(spark):
    features = build_features(history(spark, date(2024, 1, 1), 121), ZONES)
    origin = Month(2024, 4)
    train, score = before(features, origin.start), within(features, origin.start, origin.end)
    assert train.agg({"pickup_date": "max"}).first()[0] == date(2024, 3, 31)
    dates = sorted({r.pickup_date for r in score.select("pickup_date").distinct().collect()})
    assert (dates[0], dates[-1], len(dates)) == (date(2024, 4, 1), date(2024, 4, 30), 30)


SMALL_TREES = Model("M3-small", "test", _boosted_trees(3, 3))
TESTED = [m for m in MODELS.values() if not m.name.startswith("M3")] + [SMALL_TREES]


@pytest.fixture(scope="module")
def long_features(spark):
    """More than a year, so that training sees every month: once as recorded, once with an altered future."""
    return [
        build_features(history(spark, date(2024, 1, 1), 425, changed_from=changed), ZONES).persist()
        for changed in (None, date(2025, 2, 10))
    ]


@pytest.mark.parametrize("model", TESTED, ids=lambda m: m.name)
def test_predictions_do_not_depend_on_the_forecast_day_or_later(long_features, tmp_path, model):
    """End to end, for every model family: change the future, and forecasts made before it stay the same."""
    results = []
    for name, features in zip(("real", "altered"), long_features, strict=True):
        backtest(features, model, [Month(2025, 2)], tmp_path / name)
        df = load_predictions(tmp_path / name)
        results.append(df[df["pickup_date"] <= "2025-02-10"].sort_values(KEY)["raw_prediction"].to_numpy())
    assert len(results[0]) == 10 * 24 * len(ZONES)
    assert results[0] == pytest.approx(results[1], rel=1e-9)


@pytest.mark.parametrize("setting", ["last", "validation"])
def test_sealed_months_cannot_enter_forecasting(tmp_path, setting):
    (tmp_path / "configs").mkdir()
    for name in ("pipeline.toml", "forecast.toml"):
        text = (PROJECT / "configs" / name).read_text()
        if name == "forecast.toml":
            old = 'last = "2026-06"' if setting == "last" else 'validation = ["2026-01", "2026-06"]'
            assert old in text
            text = text.replace(old, old.replace("2026-06", "2026-07"))
        (tmp_path / "configs" / name).write_text(text)
    with pytest.raises(PermissionError, match="2026-07"):
        main(["validation", "--models", "B3", "--config", str(tmp_path / "configs/pipeline.toml")])


def test_strict_count_removes_only_negative_records_without_a_partner(spark, cfg, process):
    month = Month(2024, 1)
    trips = good_trips(month)
    hour = pd.Timestamp("2024-01-10 09:30:00")
    trips = with_rows(trips, [(hour, 161)] * 3)
    linked = reversal_of(trips, len(trips) - 1)
    lonely = reversal_of(trips, len(trips) - 2, trip_distance=99.0)
    process(month, pd.concat([trips, pd.DataFrame([linked, lonely])], ignore_index=True))
    zone_hour = storage.read_layer(spark, cfg, "zone_hour", [month])
    result = add_strict_count(spark, cfg, zone_hour, [month])
    assert result.count() == zone_hour.count()
    different = result.where(f"{STRICT} <> adjusted_pickup_count").collect()
    assert [(r.zone_id, r.pickup_date, r.pickup_hour) for r in different] == [(161, date(2024, 1, 10), 9)]
    assert different[0].adjusted_pickup_count - different[0][STRICT] == 1


def frame(rows):
    df = pd.DataFrame(rows, columns=["model", "pickup_date", "actual", "raw_prediction"])
    df["pickup_date"] = pd.to_datetime(df["pickup_date"])
    return df.assign(prediction=df["raw_prediction"].clip(lower=0))


def test_metrics_by_hand():
    df = frame(
        [
            ("B3", "2026-01-05", 10, 14), ("B3", "2026-01-12", 0, 2), ("B3", "2026-01-12", 30, 24),
            ("M1", "2026-01-05", 10, 13), ("M1", "2026-01-12", 0, -5), ("M1", "2026-01-12", 30, 27),
        ]
    )  # fmt: skip
    table = add_improvement(summarise(df, ["model"]), []).set_index("model")
    b3, m1 = table.loc["B3"], table.loc["M1"]
    assert (b3.mae, b3.wape, b3.bias, b3.negative_share) == (4, 12 / 40, 0, 0)
    assert b3.rmse == pytest.approx(math.sqrt(56 / 3))
    assert (m1.mae, m1.wape, m1.bias) == (2, 6 / 40, 0)  # the -5 is scored as 0, which is exact here
    assert m1.negative_share == pytest.approx(1 / 3)
    assert m1.best_baseline == "B3" and m1.mae_improvement == pytest.approx(0.5)
    interval = bootstrap_difference(df, "M1", "B3", repeats=200)
    assert interval["weeks"] == interval["weeks_better"] == 2
    assert interval["low_95"] <= interval["mae_improvement"] <= interval["high_95"]


def test_models_must_cover_the_same_hours(tmp_path):
    for model, rows in (("B3", 2), ("M1", 1)):
        folder = tmp_path / model / "2026-01"
        folder.mkdir(parents=True)
        frame([(model, "2026-01-01", 1, 1)] * rows).drop(columns="model").to_parquet(folder / "part.parquet")
    with pytest.raises(ValueError, match="same hours"):
        load_predictions(tmp_path)


def test_periods_follow_each_other():
    import tomllib

    periods = tomllib.loads((PROJECT / "configs/forecast.toml").read_text())["periods"]
    zones = json.loads((PROJECT / "data/modeling_zones.json").read_text()) if (PROJECT / "data").exists() else None
    assert periods["development"][1] < periods["validation"][0] and set(BASELINES) <= set(MODELS)
    if zones:
        assert zones["window"][1] < periods["validation"][0]
