"""Stage 4: one row per zone, local date and hour - the table both project tracks are built on."""

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from taxi_pipeline.config import Month
from taxi_pipeline.dst import LocalHour

ACTIVE = "active"  # at least one pickup
ZERO = "zero"  # the source has trips elsewhere in this hour, so no pickup here is a real zero
SOURCE_GAP = "source_gap"  # no trip anywhere in the city: the data is missing, the count is unknown
NONEXISTENT = "nonexistent_local_hour"  # skipped by the spring clock change
UNKNOWN_COUNT = (SOURCE_GAP, NONEXISTENT)


def build_zone_hour(
    trips: DataFrame, month: Month, zone_ids: list[int], nonexistent: set[LocalHour], repeated: set[LocalHour]
) -> DataFrame:
    """Complete grid of zones x hours. Counts are null, never 0, when they are unknown.

    `raw_pickup_count` counts every accepted record, `suspected_reversal_count` those linked to a trip as its
    reversal, and `adjusted_pickup_count` is the difference: the forecasting target.
    """
    spark = trips.sparkSession
    zones = spark.createDataFrame([(z,) for z in zone_ids], "zone_id int")
    hours = spark.createDataFrame(
        [(d, h, (d, h) in nonexistent, (d, h) in repeated) for d in month.days for h in range(24)],
        "pickup_date date, pickup_hour int, is_nonexistent boolean, is_repeated_hour boolean",
    )
    counts = trips.groupBy(
        "zone_id", F.to_date("pickup_ts").alias("pickup_date"), F.hour("pickup_ts").alias("pickup_hour")
    ).agg(F.count("*").alias("n"), F.count("reversal_of_row").alias("reversals"))
    city = counts.groupBy("pickup_date", "pickup_hour").agg(F.sum("n").alias("city_n"))

    grid = F.broadcast(hours.join(F.broadcast(city), ["pickup_date", "pickup_hour"], "left")).crossJoin(zones)
    status = (
        F.when(F.col("is_nonexistent"), NONEXISTENT)
        .when(F.col("city_n").isNull(), SOURCE_GAP)
        .when(F.col("n").isNull(), ZERO)
        .otherwise(ACTIVE)
    )
    known = ~F.col("hour_status").isin(*UNKNOWN_COUNT)
    raw, reversals = F.coalesce("n", F.lit(0)), F.coalesce("reversals", F.lit(0))
    return (
        grid.join(counts, ["zone_id", "pickup_date", "pickup_hour"], "left")
        .withColumn("hour_status", status)
        .select(
            "zone_id",
            "pickup_date",
            "pickup_hour",
            F.when(known, raw).cast("int").alias("raw_pickup_count"),
            F.when(known, reversals).cast("int").alias("suspected_reversal_count"),
            F.when(known, raw - reversals).cast("int").alias("adjusted_pickup_count"),
            "hour_status",
            "is_repeated_hour",
        )
    )
