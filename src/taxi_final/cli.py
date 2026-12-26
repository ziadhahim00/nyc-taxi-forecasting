"""Command line of the final evaluation: freeze, check, clusters, report."""

import argparse
import json
import tomllib
from pathlib import Path

import pandas as pd

from taxi_final.evaluate import cluster_stability, evaluate
from taxi_pipeline import protocol, storage
from taxi_pipeline.config import Config, Month, load_config, month_range, refuse_sealed
from taxi_pipeline.pipeline import code_digest
from taxi_pipeline.session import create_spark
from taxi_zones.analysis import METHODS, as_rows, save_totals
from taxi_zones.clustering import run_kmeans
from taxi_zones.profiles import hourly_totals

LABELS = {"validation": "January to June 2026", "final": "July to October 2026"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="taxi-final")
    parser.add_argument("command", choices=["freeze", "check", "clusters", "report"])
    parser.add_argument("--period", choices=LABELS, default="final", help="validation is for rehearsal")
    parser.add_argument("--config", type=Path, default=Path("configs/pipeline.toml"))
    parser.add_argument("--data-dir", type=Path, help="override paths.data_dir")
    parser.add_argument("--out", type=Path, help="report folder; reports/<period> by default")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.data_dir)
    settings = tomllib.loads(args.config.with_name("forecast.toml").read_text(encoding="utf-8"))
    months = month_range(*(Month.parse(m) for m in settings["periods"][args.period]))

    if args.command == "freeze":
        record = protocol.freeze(cfg.root, cfg.holdout, _evidence(cfg, months[0]))
        print(f"Frozen {len(record['files'])} files at {record['frozen_at']}")
        return 0
    if args.command == "check":
        problems = protocol.changed_files(cfg.root)
        print("\n".join(problems) or "Every frozen file is unchanged.")
        return 1 if problems else 0
    refuse_sealed(cfg, months)
    if args.command == "clusters":
        _clusters(cfg, months, args.period)
        return 0
    out = args.out or cfg.root / "reports" / args.period
    evaluate(cfg.root, cfg.data_dir, args.period, LABELS[args.period], out)
    cluster_stability(cfg.root, cfg.data_dir, args.period, out)
    return 0


def _evidence(cfg: Config, before: Month) -> dict:
    """What the data and the validation results were at the moment of the freeze."""
    months = {}
    for path in sorted((cfg.data_dir / "manifest").glob("????-??.json")):
        published = storage.load_manifest(cfg, Month.parse(path.stem))["published"]
        months[path.stem] = published["fingerprints"]["zone_hour"]
    if not months or max(months) >= str(before):
        raise ValueError("The development months are not complete, or a test month is already processed")
    table = pd.read_csv(cfg.root / "reports/validation/validation_overall.csv")
    return {
        "data_settings_sha256": cfg.digest,
        "data_code_sha256": code_digest(),
        "zone_hour_fingerprints": months,
        "validation_mae": dict(zip(table["model"], table["mae"], strict=True)),
    }


def _clusters(cfg: Config, months: list[Month], period: str) -> None:
    """K-Means with the frozen method and K on each new month and on all of them together."""
    frozen = json.loads((cfg.root / "protocol/zone_clusters.json").read_text(encoding="utf-8"))
    zones = [int(z) for z in frozen["clusters"]]
    spark = create_spark(cfg.spark, "final-clusters")
    try:
        needed = month_range(cfg.zone_window[0], months[-1])
        zone_hour = storage.read_layer(spark, cfg, "zone_hour", needed)
        totals = hourly_totals(zone_hour, zones, "adjusted_pickup_count", "is_repeated_hour")
        names = [str(m) for m in months]
        rows = []
        for label, members in [(m, [m]) for m in names] + [(f"{names[0]}..{names[-1]}", names)]:
            points = METHODS[frozen["method"]](totals.window(members))
            rows += as_rows(frozen["method"], label, run_kmeans(spark, points, [frozen["k"]]))
    finally:
        spark.stop()
    out = cfg.data_dir / "zones"
    out.mkdir(parents=True, exist_ok=True)
    save_totals(totals, out / f"{period}_totals.npz")
    pd.DataFrame(rows).to_csv(out / f"{period}_runs.csv", index=False)
