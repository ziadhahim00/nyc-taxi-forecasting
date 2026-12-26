"""Command line: cluster the zones, or test cluster IDs inside the forecasting models."""

import argparse
import json
import tomllib
from pathlib import Path

from taxi_forecast.backtest import backtest
from taxi_forecast.features import build_features
from taxi_pipeline import storage
from taxi_pipeline.config import Config, Month, load_config, month_range, refuse_sealed
from taxi_pipeline.session import create_spark
from taxi_zones.analysis import analyse
from taxi_zones.experiment import cluster_models


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="taxi-zones")
    parser.add_argument("command", choices=["analyse", "experiment"])
    parser.add_argument("--method", default="split-root", help="experiment only: how profiles are prepared")
    parser.add_argument("--k", type=int, default=3, help="experiment only: number of clusters")
    parser.add_argument("--config", type=Path, default=Path("configs/pipeline.toml"))
    parser.add_argument("--data-dir", type=Path, help="override paths.data_dir")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.data_dir)
    settings = tomllib.loads(args.config.with_name("forecast.toml").read_text(encoding="utf-8"))
    last = Month.parse(settings["data"]["last"])
    months = month_range(cfg.zone_window[0], last)
    origins = month_range(*(Month.parse(m) for m in settings["periods"]["validation"]))
    refuse_sealed(cfg, months + origins)
    spark = create_spark(cfg.spark, f"zones-{args.command}")
    try:
        if args.command == "analyse":
            analyse(spark, cfg, last, cfg.data_dir / "zones")
        else:
            _experiment(spark, cfg, months, origins, args.method, args.k)
        return 0
    finally:
        spark.stop()


def _experiment(spark, cfg: Config, months: list[Month], origins: list[Month], method: str, k: int) -> None:
    """Same features, months and measurements as the validation of the adopted models, saved beside it."""
    zones = json.loads((cfg.data_dir / "modeling_zones.json").read_text(encoding="utf-8"))["zones"]
    zone_hour = storage.read_layer(spark, cfg, "zone_hour", months)
    features = build_features(zone_hour, [z["zone_id"] for z in zones]).persist()
    out = cfg.data_dir / "forecast/validation-cluster"
    for model in cluster_models(method, k, cfg.data_dir / "zones/training_clusters"):
        costs = backtest(features, model, origins, out)
        (out / model.name / "costs.json").write_text(json.dumps(costs, indent=2) + "\n", encoding="utf-8")
