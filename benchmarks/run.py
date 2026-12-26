"""Measure one Spark question at a time on the published data.

    python benchmarks/run.py cores|shuffle|columns|partitions|cache|scale

Every variant runs in its own Spark application on the same machine: one unmeasured warm-up, then repeats. Bytes and
shuffle sizes come from Spark's event log. The timed work is always the project's own aggregation or read, and
variants of one experiment must return the same answer, otherwise the script fails.
"""

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw/yellow"
MONTHS = [f"{y}-{m:02d}" for y in (2024, 2025, 2026) for m in range(1, 13)][:30]
AGGREGATE = {"work": "aggregate", "months": 12}

EXPERIMENTS = {
    "scale": [{"name": f"{n} months", "work": "aggregate", "months": n} for n in (1, 3, 12, 30)],
    "cores": [{"name": f"{c} cores", "cores": c, **AGGREGATE} for c in (1, 2, 4)],
    "shuffle": [
        {"name": f"{p} partitions, AQE {'on' if aqe else 'off'}", "shuffle": p, "aqe": aqe, **AGGREGATE}
        for p, aqe in ((4, False), (8, False), (200, False), (8, True), (200, True))
    ],
    "columns": [
        {"name": "2 columns", "work": "scan", "months": 12, "columns": ["tpep_pickup_datetime", "PULocationID"]},
        {"name": "7 columns (this pipeline)", "work": "scan", "months": 12, "columns": "pipeline"},
        {"name": "all columns", "work": "scan", "months": 12, "columns": None},
    ],
    "partitions": [
        {"name": "one month, partition filter", "work": "one_month", "filter": "partition"},
        {"name": "one month, timestamp filter", "work": "one_month", "filter": "timestamp"},
        {"name": "one month, filter after a full read", "work": "one_month", "filter": "none"},
    ],
    "cache": [
        {"name": f"{n} reads, cache {'on' if c else 'off'}", "work": "reuse", "months": 3, "reads": n, "cache": c}
        for n in (1, 2, 8)
        for c in (False, True)
    ],
}


def worker(spec: dict) -> None:
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F

    from taxi_pipeline.schema import REQUIRED

    spark = (
        SparkSession.builder.master(f"local[{spec.get('cores', 4)}]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", spec.get("shuffle", 8))
        .config("spark.sql.adaptive.enabled", str(spec.get("aqe", True)).lower())
        .config("spark.eventLog.enabled", "true")
        .config("spark.eventLog.compress", "false")
        .config("spark.eventLog.dir", Path(spec["log_dir"]).as_uri())
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    files = [str(RAW / f"yellow_tripdata_{m}.parquet") for m in MONTHS[: spec.get("months", 30)]]

    def raw(columns):
        return spark.read.parquet(*files).select(*columns)

    def hourly():
        ts = F.col("tpep_pickup_datetime")
        return raw(["tpep_pickup_datetime", "PULocationID"]).groupBy(
            "PULocationID", F.to_date(ts).alias("d"), F.hour(ts).alias("h")
        ).agg(F.count("*").alias("n"))  # fmt: skip

    def aggregate():
        row = hourly().agg(F.count("*"), F.sum("n"), F.max("n")).first()
        return list(row)

    def scan():
        columns = spec["columns"]
        columns = list(REQUIRED) if columns == "pipeline" else columns or spark.read.parquet(files[0]).columns
        raw(columns).write.format("noop").mode("overwrite").save()
        return "read"

    def one_month():
        trips = spark.read.parquet(str(ROOT / "data/trips"))
        start, end = "timestamp_ntz'2025-03-01'", "timestamp_ntz'2025-04-01'"
        if spec["filter"] == "partition":
            trips = trips.where("year = 2025 and month = 3")
        elif spec["filter"] == "timestamp":
            trips = trips.where(f"pickup_ts >= {start} and pickup_ts < {end}")
        else:
            hits = F.sum(F.expr(f"cast(pickup_ts >= {start} and pickup_ts < {end} as int)"))
            zones = F.sum(F.expr(f"case when pickup_ts >= {start} and pickup_ts < {end} then zone_id end"))
            return list(trips.agg(hits, zones).first())
        return list(trips.agg(F.count("pickup_ts"), F.sum("zone_id")).first())

    def reuse():
        table = hourly()
        if spec["cache"]:
            table = table.cache()
        answers = [table.where(F.col("h") == h).agg(F.sum("n")).first()[0] for h in range(spec["reads"])]
        if spec["cache"]:
            table.unpersist(blocking=True)
        return answers

    work = {f.__name__: f for f in (aggregate, scan, one_month, reuse)}[spec["work"]]
    seconds = []
    for i in range(spec["repeats"] + 1):
        spark.sparkContext.setJobDescription(f"run {i}")
        started = time.perf_counter()
        answer = work()
        seconds.append(time.perf_counter() - started)
    spark.stop()
    print(json.dumps({"seconds": seconds[1:], "answer": answer}))


def event_metrics(log_dir: Path, repeats: int) -> dict:
    """Per-run averages over the measured runs (the warm-up is excluded)."""
    measured, totals = set(), {"read_mb": 0, "shuffle_mb": 0, "spill_mb": 0, "tasks": 0}
    log = next(log_dir.iterdir())
    for line in log.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if event["Event"] == "SparkListenerJobStart":
            if event["Properties"].get("spark.job.description", "run 0") != "run 0":
                measured.update(event["Stage IDs"])
        elif event["Event"] == "SparkListenerTaskEnd" and event["Stage ID"] in measured:
            metrics = event["Task Metrics"]
            totals["read_mb"] += metrics["Input Metrics"]["Bytes Read"] / 1e6
            totals["shuffle_mb"] += metrics["Shuffle Write Metrics"]["Shuffle Bytes Written"] / 1e6
            totals["spill_mb"] += metrics["Disk Bytes Spilled"] / 1e6
            totals["tasks"] += 1
    return {name: round(value / repeats, 1) for name, value in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=EXPERIMENTS)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    rows = []
    for spec in EXPERIMENTS[args.experiment]:
        with tempfile.TemporaryDirectory() as log_dir:
            job = json.dumps(spec | {"repeats": args.repeats, "log_dir": log_dir})
            done = subprocess.run([sys.executable, __file__, "--worker", job], capture_output=True, text=True)
            if done.returncode:
                sys.exit(done.stderr[-3000:])
            result = json.loads(done.stdout.splitlines()[-1])
            metrics = event_metrics(Path(log_dir), args.repeats)
        seconds = result.pop("seconds")
        rows.append(
            {
                "variant": spec["name"],
                "median_s": round(statistics.median(seconds), 2),
                "min_s": round(min(seconds), 2),
                "max_s": round(max(seconds), 2),
                **metrics,
                "answer": result["answer"],
            }
        )
        print(rows[-1], flush=True)
    if args.experiment in ("cores", "shuffle", "partitions") and len({str(r["answer"]) for r in rows}) != 1:
        sys.exit("Variants returned different answers")
    if args.experiment == "cache":
        for off, on in zip(rows[::2], rows[1::2], strict=True):
            if off["answer"] != on["answer"]:
                sys.exit("Variants returned different answers")
    out = ROOT / "benchmarks/results" / f"{args.experiment}.json"
    out.write_text(json.dumps({"repeats": args.repeats, "rows": rows}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(json.loads(sys.argv[2]))
    else:
        main()
