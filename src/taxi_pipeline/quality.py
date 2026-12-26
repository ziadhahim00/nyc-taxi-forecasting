"""Stage 5: checks on the staged files. An error blocks publication; a warning is only recorded."""

from dataclasses import asdict, dataclass

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from taxi_pipeline.aggregate import SOURCE_GAP, UNKNOWN_COUNT
from taxi_pipeline.clean import REASONS
from taxi_pipeline.config import Config, Month


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    severity: str
    observed: object
    expected: object

    @property
    def blocks(self) -> bool:
        return not self.passed and self.severity == "error"


class QualityError(RuntimeError):
    pass


def run_checks(
    cfg: Config,
    month: Month,
    source_rows: int,
    trips: DataFrame,
    quarantine: DataFrame,
    zone_hour: DataFrame,
    zone_count: int,
) -> tuple[list[Check], dict]:
    """Evaluate every check on data read back from disk, and return the metrics for the manifest."""
    # One distinct count per query: several in one aggregation make Spark copy every row once per count.
    t = trips.agg(
        F.count("*").alias("rows"),
        F.count("reversal_of_row").alias("reversals"),
        F.sum((F.col("pickup_ts").isNull() | F.col("zone_id").isNull()).cast("int")).alias("nulls"),
    ).first()
    source_rows_kept = trips.select("source_row").distinct().count()
    distinct_trips = trips.select("pickup_ts", "zone_id").distinct().count()
    reasons = dict.fromkeys(REASONS, 0)
    reasons.update({r["reject_reason"]: r["count"] for r in quarantine.groupBy("reject_reason").count().collect()})
    rejected = sum(reasons.values())
    # Every reversed trip must itself be an accepted trip that is not a reversal.
    linked = trips.where("reversal_of_row is not null").select(F.col("reversal_of_row").alias("source_row"))
    valid_links = trips.where("reversal_of_row is null").join(F.broadcast(linked), "source_row", "left_semi").count()
    reversed_trips = linked.distinct().count()
    unknown = F.col("hour_status").isin(*UNKNOWN_COUNT)
    g = zone_hour.agg(
        F.count("*").alias("rows"),
        F.coalesce(F.sum("raw_pickup_count"), F.lit(0)).alias("pickups"),
        F.coalesce(F.sum("suspected_reversal_count"), F.lit(0)).alias("reversals"),
        F.coalesce(F.sum("adjusted_pickup_count"), F.lit(0)).alias("adjusted"),
        F.sum(((F.col("raw_pickup_count") > 0) & (F.col("adjusted_pickup_count") <= 0)).cast("int")).alias("vanished"),
        F.sum((F.col("adjusted_pickup_count").isNull() != unknown).cast("int")).alias("bad_nulls"),
        F.sum((F.col("raw_pickup_count") == 0).cast("int")).alias("zeros"),
    ).first()

    keys = zone_hour.select("zone_id", "pickup_date", "pickup_hour").distinct().count()
    gap_hours = (
        zone_hour.where(F.col("hour_status") == SOURCE_GAP).select("pickup_date", "pickup_hour").distinct().count()
    )
    busy = zone_hour.where("raw_pickup_count > 0")
    zones_with_pickups = busy.select("zone_id").distinct().count()
    days = {r["pickup_date"] for r in busy.select("pickup_date").distinct().collect()}

    missing_days = sorted(str(d) for d in set(month.days) - days)
    unreviewed = [d for d in missing_days if d not in cfg.accepted_missing_days]
    rejected_share = rejected / source_rows if source_rows else 1.0
    grid_rows = zone_count * len(month.days) * 24
    checks = [
        Check("rows_reconcile", t["rows"] + rejected == source_rows, "error", t["rows"] + rejected, source_rows),
        Check("accepted_rows_not_multiplied", source_rows_kept == t["rows"], "error", source_rows_kept, t["rows"]),
        Check("accepted_values_present", not t["nulls"], "error", t["nulls"], 0),
        Check("all_days_present", not unreviewed, "error", unreviewed, []),
        Check("grid_complete", g["rows"] == grid_rows, "error", g["rows"], grid_rows),
        Check("grid_keys_unique", keys == g["rows"], "error", keys, g["rows"]),
        Check("pickups_preserved", g["pickups"] == t["rows"], "error", g["pickups"], t["rows"]),
        Check("reversals_one_to_one", t["reversals"] == reversed_trips, "error", t["reversals"], reversed_trips),
        Check("reversed_trips_accepted", valid_links == t["reversals"], "error", valid_links, t["reversals"]),
        Check(
            "adjusted_reconciles",
            g["reversals"] == t["reversals"] and g["adjusted"] == t["rows"] - t["reversals"],
            "error",
            [g["reversals"], g["adjusted"]],
            [t["reversals"], t["rows"] - t["reversals"]],
        ),
        Check("no_active_hour_adjusted_to_zero", g["vanished"] == 0, "error", g["vanished"], 0),
        Check("null_only_when_unknown", g["bad_nulls"] == 0, "error", g["bad_nulls"], 0),
        Check("no_source_gap_hours", gap_hours == 0, "warning", gap_hours, 0),
        Check(
            "rejected_share",
            rejected_share <= cfg.max_rejected_share,
            "warning",
            round(rejected_share, 6),
            f"<= {cfg.max_rejected_share}",
        ),
    ]
    metrics = {
        "source_rows": source_rows,
        "accepted_rows": t["rows"],
        "rejected_rows": rejected,
        "rejected_by_reason": reasons,
        "suspected_reversals": t["reversals"],
        "adjusted_pickups": t["rows"] - t["reversals"],
        "repeated_trip_rows_kept": t["rows"] - distinct_trips,
        "zones_with_pickups": zones_with_pickups,
        "zone_hour_rows": g["rows"],
        "zero_hours": g["zeros"],
        "source_gap_hours": gap_hours,
        "missing_days": missing_days,
    }
    return checks, metrics


def as_records(checks: list[Check]) -> list[dict]:
    return [asdict(check) for check in checks]
