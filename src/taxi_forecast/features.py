"""One row per zone and hour of a forecast day, using only what was recorded before that day began.

The forecast for day D is made at 00:00 on D, assuming every trip up to the end of D-1 is already available. This is
a historical simulation: TLC publishes trips weeks later, so it does not describe a live service.
"""

from datetime import date

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from taxi_forecast.holidays import federal_holidays

TARGET = "target"
KEY = ["zone_id", "pickup_date", "pickup_hour"]
CALENDAR = ["day_of_week", "is_weekend", "is_holiday", "month", "season"]
HISTORY = ["lag_24", "lag_168", "mean_4w"]
LAG_DAYS = (1, 7, 14, 21, 28)


def build_features(zone_hour: DataFrame, zones: list[int], count: str = "adjusted_pickup_count") -> DataFrame:
    """Return KEY, `zone_index`, CALENDAR, HISTORY and TARGET for the days that have four weeks of history.

    Clock changes and missing values:
    - An hour that does not exist, or that the source lost, has a null count. It is never a target and never read as 0.
    - The repeated autumn hour holds two hours of trips. It is not a target, and as history it counts half.
    - A missing `lag_168` is replaced by the mean of the remaining earlier weeks, and a missing `lag_24` by `lag_168`.
    """
    first, last = zone_hour.agg(F.min("pickup_date"), F.max("pickup_date")).first()
    index = zone_hour.sparkSession.createDataFrame([(z, i) for i, z in enumerate(zones)], "zone_id int, zone_index int")
    day = F.datediff("pickup_date", F.lit("2000-01-01"))
    usable = F.when(F.col("is_repeated_hour"), F.col(count) / 2).otherwise(F.col(count).cast("double"))
    same_hour = Window.partitionBy("zone_id", "pickup_hour").orderBy("day")
    df = zone_hour.join(F.broadcast(index), "zone_id").withColumn("day", day).withColumn("usable", usable)
    for k in LAG_DAYS:
        # A range window looks up the exact calendar day, so an absent day gives null rather than a neighbour.
        df = df.withColumn(f"d{k}", F.max("usable").over(same_hour.rangeBetween(-k, -k)))

    weeks = [F.col(f"d{k}") for k in LAG_DAYS[1:]]
    known = sum(w.isNotNull().cast("int") for w in weeks)
    mean_4w = sum(F.coalesce(w, F.lit(0.0)) for w in weeks) / F.when(known > 0, known)
    holidays = sorted(d for y in range(first.year, last.year + 1) for d in federal_holidays(y))
    month = F.month("pickup_date")
    return (
        df.withColumn("mean_4w", mean_4w)
        .withColumn("lag_168", F.coalesce("d7", "mean_4w"))
        .withColumn("lag_24", F.coalesce("d1", "lag_168"))
        .where(F.col("day") >= F.datediff(F.lit(first), F.lit("2000-01-01")) + max(LAG_DAYS))
        .where(F.col("usable").isNotNull() & ~F.col("is_repeated_hour"))
        .select(
            *KEY,
            "zone_index",
            F.weekday("pickup_date").alias("day_of_week"),  # Monday is 0
            (F.weekday("pickup_date") >= 5).cast("int").alias("is_weekend"),
            F.col("pickup_date").isin(holidays).cast("int").alias("is_holiday"),
            month.alias("month"),
            (F.floor(month % 12 / 3)).cast("int").alias("season"),  # 0 winter (Dec-Feb) ... 3 autumn
            *HISTORY,
            F.col("usable").alias(TARGET),
        )
    )


def before(features: DataFrame, origin: date) -> DataFrame:
    """Training rows for a model that is fitted at the start of `origin`."""
    return features.where(F.col("pickup_date") < F.lit(origin))


def within(features: DataFrame, start: date, end: date) -> DataFrame:
    return features.where((F.col("pickup_date") >= F.lit(start)) & (F.col("pickup_date") < F.lit(end)))
