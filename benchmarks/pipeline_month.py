"""Time one whole month through the pipeline (forced), in a scratch data directory.

    python benchmarks/pipeline_month.py --data-dir SCRATCH --month 2026-06 [--cores 4] [--no-persist]

SCRATCH must already hold the month's raw file. One unmeasured warm-up, then repeats in the same application.
"""

import argparse
import json
import statistics
import time
from dataclasses import replace
from pathlib import Path

from pyspark.sql import DataFrame

from taxi_pipeline.config import Month, load_config
from taxi_pipeline.pipeline import run_month
from taxi_pipeline.session import create_spark

parser = argparse.ArgumentParser()
parser.add_argument("--data-dir", type=Path, required=True)
parser.add_argument("--month", type=Month.parse, required=True)
parser.add_argument("--cores", type=int, default=4)
parser.add_argument("--no-persist", action="store_true")
parser.add_argument("--repeats", type=int, default=3)
args = parser.parse_args()

cfg = load_config(Path(__file__).parent.parent / "configs/pipeline.toml", args.data_dir)
spark = create_spark(replace(cfg.spark, master=f"local[{args.cores}]"))
if args.no_persist:
    DataFrame.persist = lambda self, *_: self
    DataFrame.unpersist = lambda self, *_: self
seconds, fingerprints = [], set()
for _ in range(args.repeats + 1):
    started = time.perf_counter()
    published = run_month(spark, cfg, args.month, force=True)["published"]
    seconds.append(time.perf_counter() - started)
    fingerprints.add(json.dumps(published["fingerprints"]))
spark.stop()
if len(fingerprints) != 1:
    raise SystemExit("Repeated runs produced different data")
print(
    json.dumps(
        {
            "month": str(args.month),
            "cores": args.cores,
            "persist": not args.no_persist,
            "warm_up_s": round(seconds[0], 1),
            "median_s": round(statistics.median(seconds[1:]), 1),
            "min_s": round(min(seconds[1:]), 1),
            "max_s": round(max(seconds[1:]), 1),
        }
    )
)
