"""Separate experiment: does a cluster ID help the forecasting models? The adopted M3 is not changed.

The clusters are computed inside `fit`, which receives only rows recorded before the forecast month. They therefore
cannot know anything about the period they are tested on.
"""

import json
from pathlib import Path

import numpy as np
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from taxi_forecast.features import TARGET
from taxi_forecast.models import Model, Predict, _boosted_trees, _poisson
from taxi_zones.analysis import METHODS
from taxi_zones.clustering import best_run, run_kmeans
from taxi_zones.profiles import hourly_totals

CLUSTER = "cluster_id"
SHUFFLE_SEED = 7


def training_clusters(train: DataFrame, method: str, k: int) -> dict[int, int]:
    """Zone to cluster, from the training rows alone."""
    zones = [r.zone_id for r in train.select("zone_id").distinct().orderBy("zone_id").collect()]
    points = METHODS[method](hourly_totals(train, zones, TARGET))
    labels = best_run(run_kmeans(train.sparkSession, points, [k], silhouette=False), k).labels
    return dict(zip(zones, labels, strict=True))


def _with_clusters(fit_model, method: str, k: int, shuffled: bool, log: Path | None):
    def fit(train: DataFrame) -> Predict:
        clusters = training_clusters(train, method, k)
        if shuffled:  # same group sizes, no meaning: shows how much any extra column moves the result
            labels = np.random.default_rng(SHUFFLE_SEED).permutation(list(clusters.values()))
            clusters = {z: int(c) for z, c in zip(clusters, labels, strict=True)}
        last_day = train.agg(F.max("pickup_date")).first()[0]
        if log:
            log.mkdir(parents=True, exist_ok=True)
            record = {"trained_through": str(last_day), "clusters": clusters}
            (log / f"{last_day:%Y-%m}.json").write_text(json.dumps(record) + "\n", encoding="utf-8")
        table = train.sparkSession.createDataFrame(list(clusters.items()), f"zone_id int, {CLUSTER} int")
        day_type = F.when(F.col("is_holiday") == 1, 7).otherwise(F.col("day_of_week"))
        code = (F.col(CLUSTER) * 8 + day_type) * 24 + F.col("pickup_hour")

        def add(df: DataFrame) -> DataFrame:
            return df.join(F.broadcast(table), "zone_id").withColumn("cluster_day_hour", code)

        predict = fit_model(add(train))
        return lambda df: predict(add(df))

    return fit


def cluster_models(method: str, k: int, log: Path | None = None) -> list[Model]:
    """M3 can split on the ID. M2 gets one weekly curve per cluster, which it cannot otherwise express."""
    trees = _boosted_trees(7, 60, extra=(CLUSTER,))
    poisson = _poisson(True, extra_codes=("cluster_day_hour",))
    return [
        Model("M3-cluster", "M3 plus cluster ID", _with_clusters(trees, method, k, False, log)),
        Model(
            "M3-shuffled", "M3 plus the same IDs dealt to random zones", _with_clusters(trees, method, k, True, None)
        ),
        Model("M2-cluster", "M2 plus cluster x day type x hour", _with_clusters(poisson, method, k, False, None)),
    ]
