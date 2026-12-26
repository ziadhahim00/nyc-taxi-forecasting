"""Command line: run a historical evaluation of one or more models."""

import argparse
import json
import time
import tomllib
from pathlib import Path

from taxi_forecast.backtest import backtest
from taxi_forecast.features import build_features
from taxi_forecast.models import MODELS
from taxi_forecast.sensitivity import STRICT, add_strict_count
from taxi_pipeline import storage
from taxi_pipeline.config import Month, load_config, month_range, refuse_sealed
from taxi_pipeline.session import create_spark


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="taxi-forecast")
    parser.add_argument("period", choices=["development", "validation", "final"])
    parser.add_argument("--models", nargs="+", choices=MODELS, required=True)
    parser.add_argument("--strict", action="store_true", help="drop unlinked negative-fare records from the target")
    parser.add_argument("--config", type=Path, default=Path("configs/pipeline.toml"))
    parser.add_argument("--data-dir", type=Path, help="override paths.data_dir")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.data_dir)
    settings = tomllib.loads(args.config.with_name("forecast.toml").read_text(encoding="utf-8"))
    origins = month_range(*(Month.parse(m) for m in settings["periods"][args.period]))
    first, last = (Month.parse(settings["data"][k]) for k in ("first", "last"))
    months = month_range(first, max(last, origins[-1]))
    refuse_sealed(cfg, months + origins)

    name = args.period + ("-strict" if args.strict else "")
    out = cfg.data_dir / "forecast" / name
    spark = create_spark(cfg.spark, f"forecast-{name}")
    try:
        zones = json.loads((cfg.data_dir / "modeling_zones.json").read_text(encoding="utf-8"))["zones"]
        zone_hour = storage.read_layer(spark, cfg, "zone_hour", months)
        if args.strict:
            zone_hour = add_strict_count(spark, cfg, zone_hour, months)
        count = STRICT if args.strict else "adjusted_pickup_count"
        started = time.perf_counter()
        features = build_features(zone_hour, [z["zone_id"] for z in zones], count).persist()
        print(json.dumps({"feature_rows": features.count(), "features_s": round(time.perf_counter() - started, 2)}))
        for model in args.models:
            costs = backtest(features, MODELS[model], origins, out)
            (out / model / "costs.json").write_text(json.dumps(costs, indent=2) + "\n", encoding="utf-8")
        return 0
    finally:
        spark.stop()
