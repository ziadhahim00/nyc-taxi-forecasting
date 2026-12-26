"""An alternative target without the negative-fare records that have no positive partner."""

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from taxi_pipeline import clean, ingest, storage
from taxi_pipeline.config import Config, Month

STRICT = "strict_pickup_count"


def unlinked_negative_counts(spark: SparkSession, cfg: Config, month: Month) -> DataFrame:
    """Accepted records with a negative fare that no trip explains, per zone and hour."""
    path = cfg.data_dir / "raw/yellow" / f"yellow_tripdata_{month}.parquet"
    published = storage.load_manifest(cfg, month)["published"]["sources"]["trips"]["sha256"]
    if ingest.sha256_of(path) != published:
        raise ValueError(f"{path.name} is not the file that {month} was published from")
    negative = clean.read_trips(spark, str(path)).where(F.col("fare_cents") < 0).select("source_row")
    trips = storage.read_layer(spark, cfg, "trips", [month]).where(F.col("reversal_of_row").isNull())
    return (
        trips.join(negative, "source_row")
        .groupBy("zone_id", F.to_date("pickup_ts").alias("pickup_date"), F.hour("pickup_ts").alias("pickup_hour"))
        .agg(F.count("*").cast("int").alias("unlinked_negative_count"))
    )


def add_strict_count(spark: SparkSession, cfg: Config, zone_hour: DataFrame, months: list[Month]) -> DataFrame:
    """Add STRICT = adjusted pickups minus unlinked negative-fare records. Unknown hours stay null."""
    path = cfg.data_dir / "forecast/unlinked_negative"
    for month in months:
        target = path / month.partition
        if not (target / "_SUCCESS").exists():
            unlinked_negative_counts(spark, cfg, month).coalesce(1).write.mode("overwrite").parquet(str(target))
    counts = spark.read.parquet(str(path)).drop("year", "month")
    strict = F.col("adjusted_pickup_count") - F.coalesce("unlinked_negative_count", F.lit(0))
    return zone_hour.join(counts, ["zone_id", "pickup_date", "pickup_hour"], "left").withColumn(STRICT, strict)
