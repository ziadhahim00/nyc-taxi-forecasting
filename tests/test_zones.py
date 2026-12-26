"""Zone profiles, clustering, stability measures, and clusters used inside a forecast."""

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from taxi_forecast.backtest import backtest
from taxi_forecast.features import KEY, build_features
from taxi_forecast.metrics import load_predictions
from taxi_forecast.models import _boosted_trees
from taxi_pipeline.config import Month, month_range
from taxi_zones.analysis import METHODS, load_totals, periods, save_totals, season_of
from taxi_zones.cli import main
from taxi_zones.clustering import adjusted_rand, best_run, mean_agreement, nearest_centre, run_kmeans
from taxi_zones.experiment import CLUSTER, _with_clusters, cluster_models
from taxi_zones.profiles import WEEKEND, WORKDAY, hourly_totals, mean_day, shares, split_profile
from taxi_zones.report import night_order, track_zones, zone_silhouette

PROJECT = Path(__file__).parent.parent
SCHEMA = "zone_id int, pickup_date date, pickup_hour int, adjusted_pickup_count int, is_repeated_hour boolean"
MORNING, NIGHT = [11, 12, 13], [21, 22, 23]
ZONES = MORNING + NIGHT


def pickups(zone, day, hour):
    """Morning zones peak at 8 on working days; night zones at 23. Volumes differ by a factor of ten."""
    peak = 23 if zone in NIGHT else 8 if day.weekday() < 5 else 13
    distance = min(abs(hour - peak), 24 - abs(hour - peak))
    return (zone % 10) ** 2 * (2 + 10 * max(0, 6 - distance)) + (day.toordinal() + hour) % 3


def city(spark, start, days, swapped_from=None, null=(), repeated=()):
    """From `swapped_from` on, morning and night zones exchange their behaviour."""
    swap = dict(zip(ZONES, NIGHT + MORNING, strict=True))
    rows = []
    for day in (start + timedelta(i) for i in range(days)):
        for zone in ZONES:
            source = swap[zone] if swapped_from and day >= swapped_from else zone
            for h in range(24):
                n = None if (day, h) in null else pickups(source, day, h)
                rows.append((zone, day, h, n, (day, h) in repeated))
    return spark.createDataFrame(rows, SCHEMA)


def totals_of(df, zones=ZONES):
    return hourly_totals(df, zones, "adjusted_pickup_count", "is_repeated_hour")


def test_profiles_separate_timing_from_volume_and_working_days_from_weekends(spark):
    totals = totals_of(city(spark, date(2024, 4, 1), 28))
    profile = split_profile(totals)
    assert profile.shape == (6, 48)
    assert profile[:, :24].sum(axis=1) == pytest.approx(1) and profile[:, 24:].sum(axis=1) == pytest.approx(1)
    volume = mean_day(totals, WORKDAY).sum(axis=1)
    assert volume[2] > 8 * volume[0]
    assert profile[0] == pytest.approx(profile[2], abs=0.01)  # nine times the trips, the same timing
    assert (profile[0, :24].argmax(), profile[0, 24:].argmax()) == (8, 13)


def test_average_day_uses_only_observed_hours(spark):
    lost, twice = (date(2024, 4, 2), 8), (date(2024, 4, 6), 13)
    totals = totals_of(city(spark, date(2024, 4, 1), 7, null={lost}, repeated={twice}))
    assert totals.days[0, WORKDAY, 0, 8] == 4 and totals.days[0, WORKDAY, 0, 9] == 5
    kept = [pickups(11, date(2024, 4, d), 8) for d in (1, 3, 4, 5)]
    assert mean_day(totals, WORKDAY)[0, 8] == pytest.approx(np.mean(kept))
    halved = [pickups(11, date(2024, 4, 6), 13) / 2, pickups(11, date(2024, 4, 7), 13)]
    assert mean_day(totals, WEEKEND)[0, 13] == pytest.approx(np.mean(halved))


def test_holidays_are_in_neither_group(spark):
    totals = totals_of(city(spark, date(2024, 7, 1), 7))  # Thursday the 4th is a holiday
    assert totals.days[0, :, 0, 0].tolist() == [4, 2, 1]


def test_windows_add_up_and_missing_months_are_refused(spark, tmp_path):
    totals = totals_of(city(spark, date(2024, 4, 1), 61))
    assert totals.months == ["2024-04", "2024-05"]
    assert totals.window().pickups.sum() == totals.pickups.sum()
    save_totals(totals, tmp_path / "t.npz")
    assert split_profile(load_totals(tmp_path / "t.npz")) == pytest.approx(split_profile(totals))
    with pytest.raises(ValueError, match="2024-06"):
        totals.window(["2024-05", "2024-06"])
    with pytest.raises(ValueError, match="without pickups"):
        shares(np.zeros((1, 24)))


def test_seasons():
    assert season_of(Month(2024, 12)) == season_of(Month(2025, 2)) == "2025 winter"
    assert (season_of(Month(2025, 3)), season_of(Month(2025, 11))) == ("2025 spring", "2025 autumn")
    groups = periods(month_range(Month(2024, 11), Month(2025, 3)))
    assert groups["2025 winter"] == ["2024-12", "2025-01", "2025-02"] and groups["2025-01"] == ["2025-01"]


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ([0, 0, 1, 1], [1, 1, 0, 0], 1.0),  # only the names differ
        ([0, 0, 1, 1], [0, 0, 1, 2], 4 / 7),
        ([0, 0, 1, 1], [0, 1, 0, 1], -0.5),
        ([0, 0, 0, 1, 1, 1], [0, 0, 1, 1, 2, 2], 0.24242424),
    ],
)
def test_adjusted_rand_known_values(a, b, expected):
    assert adjusted_rand(a, b) == adjusted_rand(b, a) == pytest.approx(expected)


def test_adjusted_rand_is_near_zero_for_unrelated_groups():
    rng = np.random.default_rng(0)
    assert abs(mean_agreement([rng.integers(0, 3, 50) for _ in range(40)])) < 0.02
    with pytest.raises(ValueError):
        adjusted_rand([0, 1], [0, 1, 1])


@pytest.mark.parametrize("method", METHODS)
def test_kmeans_groups_by_timing_not_by_volume(spark, method):
    totals = totals_of(city(spark, date(2024, 4, 1), 28))
    points = METHODS[method](totals)
    runs = run_kmeans(spark, points, [2, 3], seeds=range(1, 6))
    assert [(r.k, r.seed) for r in runs] == [(k, s) for k in (2, 3) for s in range(1, 6)]
    best = best_run(runs, 2)
    assert adjusted_rand(best.labels, [0, 0, 0, 1, 1, 1]) == 1
    assert best.cost == min(r.cost for r in runs if r.k == 2)
    assert nearest_centre(points, best.centres).tolist() == list(best.labels)
    assert zone_silhouette(points, np.array(best.labels)).mean() == pytest.approx(best.silhouette)


def test_groups_are_numbered_by_night_share_and_a_change_is_tracked(spark):
    totals = totals_of(city(spark, date(2025, 11, 1), 92, swapped_from=date(2026, 1, 1)))
    window = totals.window(["2025-11", "2025-12"])
    labels = night_order(np.array([1, 1, 1, 0, 0, 0]), window)
    assert labels.tolist() == [0, 0, 0, 1, 1, 1]
    assert track_zones(totals, labels).tolist() == [[0, 0, 0, 1, 1, 1]] * 2 + [[1, 1, 1, 0, 0, 0]]


def test_forecast_clusters_come_from_training_rows_only(spark, tmp_path):
    """Zones swap behaviour in the forecast month. Clusters and earlier forecasts must not notice."""
    origin, swap = Month(2025, 2), date(2025, 2, 10)
    clusters, results = [], []
    for name, changed in (("real", None), ("altered", swap)):
        features = build_features(city(spark, date(2024, 1, 1), 425, swapped_from=changed), ZONES).persist()
        log = tmp_path / name / "clusters"
        model = cluster_models("split", 2, log)[0]
        small = type(model)(model.name, "", _with_clusters(_boosted_trees(3, 3, (CLUSTER,)), "split", 2, False, log))
        backtest(features, small, [origin], tmp_path / name)
        clusters.append(json.loads((log / "2025-01.json").read_text()))
        df = load_predictions(tmp_path / name)
        results.append(df[df["pickup_date"] <= pd.Timestamp(swap)].sort_values(KEY)["raw_prediction"].to_numpy())
    assert clusters[0] == clusters[1] and clusters[0]["trained_through"] == "2025-01-31"
    assert adjusted_rand(list(clusters[0]["clusters"].values()), [0, 0, 0, 1, 1, 1]) == 1
    assert len(results[0]) == 10 * 24 * len(ZONES) and results[0] == pytest.approx(results[1], rel=1e-9)


@pytest.mark.parametrize("command", ["analyse", "experiment"])
def test_sealed_months_cannot_enter_clustering(tmp_path, command):
    (tmp_path / "configs").mkdir()
    for name in ("pipeline.toml", "forecast.toml"):
        text = (PROJECT / "configs" / name).read_text().replace('last = "2026-06"', 'last = "2026-07"')
        (tmp_path / "configs" / name).write_text(text)
    with pytest.raises(PermissionError, match="2026-07"):
        main([command, "--config", str(tmp_path / "configs/pipeline.toml")])
