"""Rolling-origin evaluation: forecast each month with a model trained on everything before it."""

import json
import shutil
import time
from pathlib import Path

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from taxi_forecast.features import KEY, TARGET, before, within
from taxi_forecast.models import OUTPUT, Model
from taxi_pipeline.config import Month


def backtest(features: DataFrame, model: Model, origins: list[Month], out: Path) -> list[dict]:
    """Write one row per forecast hour to `out/model/origin` and return the cost of each origin.

    Within a month the model is fixed, but its lags move forward day by day, as they would in a daily next-day run.
    """
    costs = []
    for origin in origins:
        train = before(features, origin.start).persist()
        train_rows = train.count()
        started = time.perf_counter()
        predict = model.fit(train)
        fitted = time.perf_counter()
        target = out / model.name / str(origin)
        shutil.rmtree(target, ignore_errors=True)
        predictions = predict(within(features, origin.start, origin.end)).select(
            *KEY,
            F.col(TARGET).alias("actual"),
            OUTPUT,
            F.greatest(F.col(OUTPUT), F.lit(0.0)).alias("prediction"),  # a count cannot be negative
        )
        predictions.coalesce(1).write.parquet(str(target))
        costs.append(
            {
                "model": model.name,
                "origin": str(origin),
                "train_rows": train_rows,
                "fit_s": round(fitted - started, 2),
                "predict_s": round(time.perf_counter() - fitted, 2),
            }
        )
        train.unpersist()
        print(json.dumps(costs[-1]), flush=True)
    return costs
