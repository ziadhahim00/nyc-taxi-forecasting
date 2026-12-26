"""Run one month end to end."""

import hashlib
import platform
from datetime import UTC, datetime
from pathlib import Path

import pyspark
from pyspark.sql import SparkSession
from pyspark.storagelevel import StorageLevel

from taxi_pipeline import aggregate, clean, ingest, quality, reversals, schema, storage
from taxi_pipeline.config import Config, Month, refuse_sealed
from taxi_pipeline.dst import dst_hours

# Modules whose code decides what the data looks like; a change to any of them reprocesses a month.
_DATA_MODULES = ("aggregate", "clean", "dst", "pipeline", "quality", "reversals", "schema")


def code_digest() -> str:
    digest = hashlib.sha256()
    for name in _DATA_MODULES:
        text = (Path(__file__).parent / f"{name}.py").read_text(encoding="utf-8")
        digest.update(text.encode())
    return digest.hexdigest()


def run_month(
    spark: SparkSession,
    cfg: Config,
    month: Month,
    trip_file: Path | None = None,
    lookup_file: Path | None = None,
    refresh: bool = False,
    force: bool = False,
) -> dict:
    """Process a month and return its manifest. Unchanged inputs, settings and code are skipped."""
    refuse_sealed(cfg, [month])
    trips_raw = ingest.fetch_trips(cfg, month, trip_file, refresh)
    lookup_raw = ingest.fetch_lookup(cfg, lookup_file, refresh)
    inputs = {
        "trips_sha256": trips_raw.sha256,
        "lookup_sha256": lookup_raw.sha256,
        "config_sha256": cfg.digest,
        "code_sha256": code_digest(),
    }
    manifest = storage.load_manifest(cfg, month)
    if not force and storage.is_published(cfg, month) and manifest["published"]["inputs"] == inputs:
        return manifest | {"skipped": True}

    attempt = {"status": "processing", "started_at": _now(), "inputs": inputs}
    manifest["last_attempt"] = attempt
    if not storage.is_published(cfg, month):
        manifest["published"] = None
    storage.save_manifest(cfg, month, manifest)
    storage.discard_staging(cfg, month)
    try:
        published = _build(spark, cfg, month, trips_raw, lookup_raw, attempt)
    except Exception as error:
        # The previously published partitions, if any, are still in place and still valid.
        attempt.update(status="failed", finished_at=_now(), error=f"{type(error).__name__}: {error}"[:2000])
        storage.save_manifest(cfg, month, manifest)
        raise

    attempt["status"] = "publishing"
    storage.save_manifest(cfg, month, manifest)
    storage.swap_in(cfg, month)
    spark.catalog.clearCache()
    attempt.update(status="published", finished_at=_now())
    manifest["published"] = published | {"inputs": inputs, "published_at": attempt["finished_at"]}
    storage.save_manifest(cfg, month, manifest)
    storage.discard_staging(cfg, month)
    return manifest | {"skipped": False}


def _build(spark, cfg, month, trips_raw, lookup_raw, attempt) -> dict:
    source_rows, columns = ingest.parquet_footer(trips_raw.path)
    schema.validate_trip_schema(columns)
    all_zones = schema.load_zone_ids(lookup_raw.path)
    zones = [z for z in all_zones if z not in cfg.excluded_zones]
    nonexistent, repeated = dst_hours(month, cfg.local_timezone)

    staging = storage.staging_dir(cfg, month)
    raw = clean.read_trips(spark, str(trips_raw.path))
    classified = clean.classify(raw, cfg, month, all_zones, nonexistent).persist(StorageLevel.MEMORY_AND_DISK)
    try:
        reversals.link_reversals(clean.accepted(classified)).coalesce(1).write.parquet(str(staging / "trips"))
        clean.quarantined(classified).coalesce(1).write.parquet(str(staging / "quarantine"))
    finally:
        classified.unpersist()

    # Everything below reads the files just written, so the checks cover what will be published.
    trips = spark.read.parquet(str(staging / "trips"))
    quarantine = spark.read.parquet(str(staging / "quarantine"))
    aggregate.build_zone_hour(trips, month, zones, nonexistent, repeated).coalesce(1).sortWithinPartitions(
        "zone_id", "pickup_date", "pickup_hour"
    ).write.parquet(str(staging / "zone_hour"))
    zone_hour = spark.read.parquet(str(staging / "zone_hour"))

    checks, metrics = quality.run_checks(cfg, month, source_rows, trips, quarantine, zone_hour, len(zones))
    attempt["checks"] = quality.as_records(checks)
    blocking = [c for c in checks if c.blocks]
    if blocking:
        raise quality.QualityError("; ".join(f"{c.name}: got {c.observed}, expected {c.expected}" for c in blocking))

    return {
        "layout": storage.LAYOUT,
        "sources": {
            name: {"origin": raw_file.origin, "sha256": raw_file.sha256, "size_bytes": raw_file.size_bytes}
            for name, raw_file in (("trips", trips_raw), ("lookup", lookup_raw))
        },
        "source_schema": columns,
        "metrics": metrics,
        "nonexistent_hours": sorted(f"{d} {h:02d}:00" for d, h in nonexistent),
        "repeated_hours": sorted(f"{d} {h:02d}:00" for d, h in repeated),
        "fingerprints": {
            "trips": storage.fingerprint(trips),
            "quarantine": storage.fingerprint(quarantine),
            "zone_hour": storage.fingerprint(zone_hour),
        },
        "environment": {
            "python": platform.python_version(),
            "pyspark": pyspark.__version__,
            "java": spark.sparkContext._jvm.System.getProperty("java.version"),
        },
    }


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
