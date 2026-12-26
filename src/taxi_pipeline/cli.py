"""Command line: run months, choose modelling zones, or show status."""

import argparse
import sys
import time
from pathlib import Path

from taxi_pipeline import storage, zones
from taxi_pipeline.config import Month, SealedMonthError, load_config, month_range, refuse_sealed
from taxi_pipeline.pipeline import run_month
from taxi_pipeline.session import create_spark


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="taxi")
    parser.add_argument("--config", type=Path, default=Path("configs/pipeline.toml"))
    parser.add_argument("--data-dir", type=Path, help="override paths.data_dir")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="process one month, or a range")
    run.add_argument("--month", type=Month.parse, required=True, help="for example 2024-01")
    run.add_argument("--through", type=Month.parse, help="last month of a range that starts at --month")
    run.add_argument("--trip-file", type=Path, help="use this local file instead of downloading")
    run.add_argument("--lookup-file", type=Path, help="use this local zone lookup instead of downloading")
    run.add_argument("--refresh", action="store_true", help="download again and compare hashes")
    run.add_argument("--force", action="store_true", help="reprocess even if nothing changed")
    commands.add_parser("select-zones", help="rank zones over the training window in the settings")
    commands.add_parser("status", help="list processed months")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.data_dir)
    if args.command == "run":
        months = month_range(args.month, args.through or args.month)
        if not months:
            parser.error("--through is before --month")
        if len(months) > 1 and args.trip_file:
            parser.error("--trip-file works with a single month")
        try:
            refuse_sealed(cfg, months)
        except SealedMonthError as error:
            parser.error(str(error))

    if args.command == "status":
        for path in sorted((cfg.data_dir / "manifest").glob("????-??.json")):
            month = Month.parse(path.stem)
            manifest = storage.load_manifest(cfg, month)
            accepted = manifest["published"]["metrics"]["accepted_rows"] if manifest["published"] else "-"
            print(f"{month}  last attempt: {manifest['last_attempt']['status']:<10}  published rows: {accepted}")
        return 0

    spark = create_spark(cfg.spark)
    try:
        if args.command == "run":
            return _run(spark, cfg, months, args)
        chosen = zones.select_modeling_zones(spark, cfg)
        print("Unchanged, kept." if chosen["skipped"] else "Selected.")
        print(f"{len(chosen['zones'])} zones, {chosen['share_of_pickups']:.2%} of adjusted pickups")
        return 0
    finally:
        spark.stop()


def _run(spark, cfg, months, args) -> int:
    """Months are independent: one that fails is reported and the others still run."""
    failed = []
    for month in months:
        started = time.perf_counter()
        try:
            manifest = run_month(spark, cfg, month, args.trip_file, args.lookup_file, args.refresh, args.force)
        except Exception as error:
            failed.append(str(month))
            print(f"{month}  FAILED  {type(error).__name__}: {str(error)[:500]}", flush=True)
            continue
        metrics = manifest["published"]["metrics"]
        print(
            f"{month}  {'unchanged' if manifest['skipped'] else 'published'}  "
            f"source {metrics['source_rows']:,}  rejected {metrics['rejected_rows']:,}  "
            f"reversals {metrics['suspected_reversals']:,}  adjusted {metrics['adjusted_pickups']:,}  "
            f"{time.perf_counter() - started:.1f}s",
            flush=True,
        )
        for check in manifest["last_attempt"].get("checks", []):
            if not check["passed"]:
                print(f"         warning {check['name']}: got {check['observed']}, expected {check['expected']}")
    if failed:
        print(f"Failed months: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
