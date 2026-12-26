"""Baselines and Spark MLlib models behind one interface: fit(training rows) -> predict(rows)."""

from collections.abc import Callable
from dataclasses import dataclass

from pyspark.ml import Pipeline
from pyspark.ml.feature import OneHotEncoder, VectorAssembler, VectorIndexer
from pyspark.ml.regression import GBTRegressor, GeneralizedLinearRegression, LinearRegression
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from taxi_forecast.features import HISTORY, TARGET

OUTPUT = "raw_prediction"
SEED = 42
Predict = Callable[[DataFrame], DataFrame]


@dataclass(frozen=True)
class Model:
    name: str
    description: str
    fit: Callable[[DataFrame], Predict]


def _group_mean(*keys: str) -> Callable[[DataFrame], Predict]:
    def fit(train: DataFrame) -> Predict:
        rows = train.groupBy(*keys).agg(F.avg(TARGET).alias(OUTPUT)).collect()
        table = train.sparkSession.createDataFrame(rows)
        return lambda df: df.join(F.broadcast(table), list(keys), "left")

    return fit


def _column(name: str) -> Callable[[DataFrame], Predict]:
    return lambda train: lambda df: df.withColumn(OUTPUT, F.col(name))


def _linear_inputs(df: DataFrame, log_history: bool) -> DataFrame:
    """Category codes and history columns for the two linear models.

    `day_type` is the day of the week with holidays as an eighth type. Each history column gets one slope per day type:
    yesterday says less about Monday, and last week says less about a holiday.
    """
    day_type = F.when(F.col("is_holiday") == 1, 7).otherwise(F.col("day_of_week"))
    df = (
        df.withColumn("day_type", day_type)
        .withColumn("zone_hour", F.col("zone_index") * 24 + F.col("pickup_hour"))
        .withColumn("day_type_hour", F.col("day_type") * 24 + F.col("pickup_hour"))
        .withColumn("season_hour", F.col("season") * 24 + F.col("pickup_hour"))
    )
    for name in HISTORY:
        value = F.log1p(name) if log_history else F.col(name)
        df = df.withColumn(f"x_{name}", value)
        for d in range(8):
            df = df.withColumn(f"x_{name}_{d}", F.when(F.col("day_type") == d, value).otherwise(0.0))
    return df


def _linear(
    make_estimator: Callable, log_history: bool, interactions: bool, extra_codes: tuple[str, ...] = ()
) -> Callable[[DataFrame], Predict]:
    codes = ["zone_hour", "month"] + (["day_type_hour", "season_hour"] if interactions else ["day_of_week", "season"])
    codes += extra_codes
    history = [f"x_{n}_{d}" for n in HISTORY for d in range(8)] if interactions else [f"x_{n}" for n in HISTORY]
    inputs = [f"{c}_vec" for c in codes] + ["is_weekend", "is_holiday"] + history

    def fit(train: DataFrame) -> Predict:
        encoder = OneHotEncoder(inputCols=codes, outputCols=[f"{c}_vec" for c in codes])
        assembler = VectorAssembler(inputCols=inputs, outputCol="features")
        model = Pipeline(stages=[encoder, assembler, make_estimator()]).fit(_linear_inputs(train, log_history))
        return lambda df: model.transform(_linear_inputs(df, log_history))

    return fit


def _linear_regression(interactions: bool):
    def estimator():
        # The one-hot groups overlap, so a very small ridge penalty makes the solution unique.
        return LinearRegression(labelCol=TARGET, predictionCol=OUTPUT, regParam=1e-3, solver="normal")

    return _linear(estimator, log_history=False, interactions=interactions)


def _poisson(interactions: bool, extra_codes: tuple[str, ...] = ()):
    def estimator():
        return GeneralizedLinearRegression(
            family="poisson", link="log", labelCol=TARGET, predictionCol=OUTPUT, regParam=1e-6, maxIter=25
        )

    return _linear(estimator, True, interactions, extra_codes)


def _boosted_trees(depth: int, trees: int, extra: tuple[str, ...] = ()):
    inputs = [
        "zone_index",
        "pickup_hour",
        "day_of_week",
        "is_weekend",
        "is_holiday",
        "month",
        "season",
        *HISTORY,
        *extra,
    ]

    def fit(train: DataFrame) -> Predict:
        assembler = VectorAssembler(inputCols=inputs, outputCol="assembled")
        # At most 50 distinct values (zone, hour, calendar) means categorical; the history columns stay numeric.
        indexer = VectorIndexer(inputCol="assembled", outputCol="features", maxCategories=50)
        trees_estimator = GBTRegressor(
            labelCol=TARGET,
            predictionCol=OUTPUT,
            maxDepth=depth,
            maxIter=trees,
            stepSize=0.1,
            maxBins=128,
            minInstancesPerNode=50,
            maxMemoryInMB=1024,
            seed=SEED,
        )
        return Pipeline(stages=[assembler, indexer, trees_estimator]).fit(train).transform

    return fit


_ALL = [
    Model("B0", "Mean of zone x hour", _group_mean("zone_id", "pickup_hour")),
    Model("B1", "Mean of zone x hour x day of week", _group_mean("zone_id", "pickup_hour", "day_of_week")),
    Model("B2", "Seasonal naive: same hour one week earlier", _column("lag_168")),
    Model("B3", "Mean of the same hour in the previous four weeks", _column("mean_4w")),
    Model("M1-simple", "Linear regression, zone x hour", _linear_regression(False)),
    Model("M1-interactions", "M1-simple plus day type and season interactions", _linear_regression(True)),
    Model("M2-simple", "Poisson regression, zone x hour, log history", _poisson(False)),
    Model("M2-interactions", "M2-simple plus day type and season interactions", _poisson(True)),
    Model("M3-depth5", "Gradient-boosted trees, 60 trees of depth 5", _boosted_trees(5, 60)),
    Model("M3-depth7", "Gradient-boosted trees, 60 trees of depth 7", _boosted_trees(7, 60)),
]
MODELS = {m.name: m for m in _ALL}
BASELINES = ("B0", "B1", "B2", "B3")
