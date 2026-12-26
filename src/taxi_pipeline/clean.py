"""Stage 3: give every source row exactly one outcome - accepted, or rejected with its first reason."""

from datetime import datetime, timedelta
from functools import reduce
from operator import or_

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from taxi_pipeline.config import Config, Month
from taxi_pipeline.dst import LocalHour

MISSING_TIMESTAMP = "missing_timestamp"
OUTSIDE_MONTH = "outside_month"
INVALID_ZONE = "invalid_zone_id"
EXCLUDED_ZONE = "excluded_zone"
NONEXISTENT_TIME = "nonexistent_local_time"
REASONS = (MISSING_TIMESTAMP, OUTSIDE_MONTH, INVALID_ZONE, EXCLUDED_ZONE, NONEXISTENT_TIME)


def ntz(moment: datetime):
    """A zone-less literal. A plain F.lit(datetime) would be a zone-aware timestamp."""
    return F.lit(moment.isoformat(sep=" ")).cast("timestamp_ntz")


def read_trips(spark: SparkSession, path: str) -> DataFrame:
    """The consumed columns plus each row's position in the source file, for traceability."""
    return spark.read.parquet(path).select(
        F.col("_metadata.row_index").alias("source_row"),
        F.col("tpep_pickup_datetime").cast("timestamp_ntz").alias("pickup_ts"),
        F.col("PULocationID").cast("double").alias("raw_zone_id"),
        F.col("VendorID").cast("long").alias("vendor_id"),
        F.col("tpep_dropoff_datetime").cast("timestamp_ntz").alias("dropoff_ts"),
        "trip_distance",
        F.round(F.col("fare_amount") * 100).cast("long").alias("fare_cents"),
        F.round(F.col("total_amount") * 100).cast("long").alias("total_cents"),
    )


def classify(
    trips: DataFrame, cfg: Config, month: Month, zone_ids: list[int], nonexistent: set[LocalHour]
) -> DataFrame:
    """Add `zone_id` (null unless listed) and `reject_reason` (null when accepted).

    Repeated trips are kept: without a trip identifier in the source, two identical rows can be two trips.
    """
    spark = trips.sparkSession
    zones = spark.createDataFrame([(float(z), z) for z in zone_ids], "raw_zone_id double, zone_id int")
    ts = F.col("pickup_ts")
    in_missing_hour = reduce(
        or_,
        [
            (ts >= ntz(start)) & (ts < ntz(start + timedelta(hours=1)))
            for start in (datetime(d.year, d.month, d.day, h) for d, h in sorted(nonexistent))
        ],
        F.lit(False),
    )
    month_start = datetime.combine(month.start, datetime.min.time())
    month_end = datetime.combine(month.end, datetime.min.time())
    reason = (
        F.when(ts.isNull(), MISSING_TIMESTAMP)
        .when((ts < ntz(month_start)) | (ts >= ntz(month_end)), OUTSIDE_MONTH)
        .when(F.col("zone_id").isNull(), INVALID_ZONE)
        .when(F.col("zone_id").isin(*cfg.excluded_zones), EXCLUDED_ZONE)
        .when(in_missing_hour, NONEXISTENT_TIME)
    )
    return trips.join(F.broadcast(zones), "raw_zone_id", "left").withColumn("reject_reason", reason)


def accepted(classified: DataFrame) -> DataFrame:
    return classified.where(F.col("reject_reason").isNull()).drop("raw_zone_id", "reject_reason")


def quarantined(classified: DataFrame) -> DataFrame:
    return classified.where(F.col("reject_reason").isNotNull()).select(
        "source_row", "pickup_ts", "raw_zone_id", "reject_reason"
    )
