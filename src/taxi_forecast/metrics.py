"""Forecast quality from saved predictions. Works on pandas frames with actual, raw_prediction and prediction."""

from pathlib import Path

import numpy as np
import pandas as pd

from taxi_forecast.models import BASELINES


def load_predictions(folder: Path) -> pd.DataFrame:
    """Every model's predictions in `folder`, one row per model, zone, date and hour."""
    frames = [
        pd.read_parquet(path).assign(model=path.parent.name, origin=path.name)
        for path in sorted(folder.glob("*/????-??"))
    ]
    df = pd.concat(frames, ignore_index=True)
    df["pickup_date"] = pd.to_datetime(df["pickup_date"])
    keys = df.groupby("model").size()
    if df["prediction"].isna().any() or keys.nunique() != 1:
        raise ValueError(f"Models do not cover the same hours, or a prediction is missing: {keys.to_dict()}")
    return df


def summarise(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """MAE, RMSE, WAPE, bias and negative share for each group. Errors use the prediction clipped at zero."""
    error = df["prediction"] - df["actual"]
    parts = df[by].assign(
        actual=df["actual"], error=error, absolute=error.abs(), squared=error**2, negative=df["raw_prediction"] < 0
    )
    g = parts.groupby(by, observed=True)
    total = g["actual"].sum()
    return pd.DataFrame(
        {
            "hours": g.size(),
            "actual_pickups": total,
            "mae": g["absolute"].mean(),
            "rmse": np.sqrt(g["squared"].mean()),
            "wape": g["absolute"].sum() / total,
            "bias": g["error"].mean(),
            "bias_share": g["error"].sum() / total,
            "negative_share": g["negative"].mean(),
        }
    ).reset_index()


def add_improvement(table: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Relative reduction of each error against the baseline with the lowest MAE in the same group."""
    baselines = table[table["model"].isin(BASELINES)]
    keys = by or [None]
    best = baselines.sort_values("mae").groupby(by).head(1) if by else baselines.nsmallest(1, "mae")
    best = best[[*by, "model", "mae", "rmse", "wape"]].rename(
        columns={"model": "best_baseline", "mae": "base_mae", "rmse": "base_rmse", "wape": "base_wape"}
    )
    merged = table.merge(best, on=by) if keys != [None] else table.merge(best, how="cross")
    for metric in ("mae", "rmse", "wape"):
        merged[f"{metric}_improvement"] = 1 - merged[metric] / merged.pop(f"base_{metric}")
    return merged


def bootstrap_difference(df: pd.DataFrame, model: str, reference: str, repeats: int = 5000, seed: int = 42) -> dict:
    """Interval for the MAE reduction of `model` against `reference`, resampling whole weeks.

    Hours of the same day and zone are strongly related, so single rows must not be treated as independent.
    """
    pair = df[df["model"].isin([model, reference])]
    absolute = (pair["prediction"] - pair["actual"]).abs()
    week = pair["pickup_date"].dt.to_period("W-SUN").astype(str)
    sums = absolute.groupby([week, pair["model"]]).agg(["sum", "size"]).unstack()
    ours, theirs = sums["sum"][model].to_numpy(), sums["sum"][reference].to_numpy()
    picks = np.random.default_rng(seed).integers(0, len(sums), (repeats, len(sums)))
    draws = 1 - ours[picks].sum(axis=1) / theirs[picks].sum(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return {
        "model": model,
        "reference": reference,
        "weeks": len(sums),
        "weeks_better": int((ours < theirs).sum()),
        "mae_improvement": float(1 - ours.sum() / theirs.sum()),
        "low_95": float(low),
        "high_95": float(high),
    }
