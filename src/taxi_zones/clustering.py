"""K-Means runs over several K and seeds, and the agreement between two groupings."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.linalg import Vectors
from pyspark.sql import SparkSession

SEEDS = tuple(range(1, 21))


@dataclass(frozen=True)
class Run:
    k: int
    seed: int
    cost: float
    silhouette: float | None
    labels: tuple[int, ...]  # one per zone, in the order of the input rows
    centres: np.ndarray


def standardise(profile: np.ndarray, like: np.ndarray | None = None) -> np.ndarray:
    """Zero mean and unit deviation for each hour, measured on `like` when a fixed scale is needed."""
    source = profile if like is None else like
    return (profile - source.mean(axis=0)) / source.std(axis=0, ddof=1)


def run_kmeans(
    spark: SparkSession, points: np.ndarray, ks, seeds=SEEDS, silhouette: bool = True, init: str = "k-means||"
) -> list[Run]:
    """Fit every K with every seed. Fits are small, so several are sent to Spark at the same time."""
    rows = [(i, Vectors.dense(p)) for i, p in enumerate(points)]
    df = spark.createDataFrame(rows, ["row", "features"]).coalesce(1).cache()
    df.count()
    evaluator = ClusteringEvaluator(metricName="silhouette", distanceMeasure="squaredEuclidean")

    def fit(task: tuple[int, int]) -> Run:
        k, seed = task
        model = KMeans(k=k, seed=seed, initMode=init, maxIter=100, tol=1e-4).fit(df)
        predicted = model.transform(df)
        labels = tuple(r.prediction for r in predicted.select("row", "prediction").orderBy("row").collect())
        score = evaluator.evaluate(predicted) if silhouette and len(set(labels)) > 1 else None
        return Run(k, seed, model.summary.trainingCost, score, labels, np.array(model.clusterCenters()))

    try:
        with ThreadPoolExecutor(4) as pool:
            return list(pool.map(fit, [(k, s) for k in ks for s in seeds]))
    finally:
        df.unpersist()


def best_run(runs: list[Run], k: int) -> Run:
    """The seed with the lowest within-group distance; a tie goes to the smaller seed."""
    return min((r for r in runs if r.k == k), key=lambda r: (round(r.cost, 8), r.seed))


def nearest_centre(points: np.ndarray, centres: np.ndarray) -> np.ndarray:
    return ((points[:, None, :] - centres[None]) ** 2).sum(axis=2).argmin(axis=1)


def adjusted_rand(a, b) -> float:
    """Agreement of two groupings of the same zones: 1 when identical, about 0 when unrelated. Labels are ignored."""
    a, b = np.unique(a, return_inverse=True)[1], np.unique(b, return_inverse=True)[1]
    if len(a) != len(b):
        raise ValueError("Both groupings must cover the same zones")
    table = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(table, (a, b), 1)

    def pairs(n):
        return (n * (n - 1) / 2).sum()

    together, in_a, in_b = pairs(table), pairs(table.sum(axis=1)), pairs(table.sum(axis=0))
    expected = in_a * in_b / pairs(np.array([len(a)]))
    maximum = (in_a + in_b) / 2
    return 1.0 if maximum == expected else float((together - expected) / (maximum - expected))


def mean_agreement(groupings: list) -> float:
    """Average adjusted Rand index over all pairs."""
    return float(np.mean([adjusted_rand(a, b) for a, b in combinations(groupings, 2)]))
