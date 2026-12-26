"""Tables and charts for one evaluation period. Written and rehearsed on the validation months before the freeze."""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from taxi_forecast.metrics import add_improvement, bootstrap_difference, load_predictions, summarise
from taxi_forecast.models import BASELINES
from taxi_forecast.report import (
    COLOURS,
    GRID,
    INK,
    MUTED,
    NAMES,
    OTHER,
    SHORT,
    add_groups,
    chart_days,
    chart_lines,
    chart_zones,
    costs,
)
from taxi_zones.analysis import load_totals
from taxi_zones.clustering import adjusted_rand
from taxi_zones.report import NAMES as CLUSTER_NAMES
from taxi_zones.report import _save as save_figure
from taxi_zones.report import _style as style
from taxi_zones.report import _title as title
from taxi_zones.report import best_labels, chart_errors, track_zones

MODEL, RIVAL, BASELINE = "M3", "M2", "B1"  # fixed before the test months were opened
REPEATS, SEED = 5000, 42


def intervals(df: pd.DataFrame) -> pd.DataFrame:
    """95% intervals of each model's own metrics, resampling whole weeks as in `bootstrap_difference`."""
    error = df["prediction"] - df["actual"]
    parts = pd.DataFrame(
        {
            "model": df["model"],
            "week": df["pickup_date"].dt.to_period("W-SUN").astype(str),
            "absolute": error.abs(),
            "squared": error**2,
            "error": error,
            "actual": df["actual"],
            "n": 1,
        }
    )
    sums = parts.groupby(["model", "week"]).sum()
    weeks = sums.index.get_level_values("week").unique()
    picks = np.random.default_rng(SEED).integers(0, len(weeks), (REPEATS, len(weeks)))
    rows = []
    for model, block in sums.groupby(level="model"):
        total = {c: block[c].to_numpy()[picks].sum(axis=1) for c in block.columns}
        draws = {
            "mae": total["absolute"] / total["n"],
            "rmse": np.sqrt(total["squared"] / total["n"]),
            "wape": total["absolute"] / total["actual"],
            "bias_share": total["error"] / total["actual"],
        }
        row = {"model": model, "weeks": len(weeks)}
        for metric, values in draws.items():
            row[f"{metric}_low"], row[f"{metric}_high"] = np.quantile(values, [0.025, 0.975])
        rows.append(row)
    return pd.DataFrame(rows)


def chart_models(table: pd.DataFrame, path: Path, period: str) -> None:
    rows = table.sort_values("mae", ascending=False)
    fig, ax = matplotlib.pyplot.subplots(figsize=(9, 4.4), layout="constrained")
    title(fig, "Average error of each model", f"MAE in pickups per zone and hour, {period}. Lines are 95% intervals")
    at = range(len(rows))
    ax.barh(at, rows["mae"], height=0.6, color=[COLOURS.get(m, OTHER) for m in rows["model"]])
    ax.hlines(at, rows["mae_low"], rows["mae_high"], color=INK, lw=1.4)
    for i, r in zip(at, rows.itertuples(), strict=True):
        ax.text(r.mae_high, i, f"  {r.mae:.1f}", va="center", fontsize=9, color=INK)
    style(ax)
    ax.grid(visible=False)
    ax.set_yticks(at, [NAMES[m] for m in rows["model"]])
    ax.xaxis.set_visible(False)
    ax.spines["bottom"].set_visible(False)
    save_figure(fig, path)


def chart_all_months(table: pd.DataFrame, path: Path) -> None:
    """Validation and test months on one axis; the test months are shaded."""
    fig, ax = matplotlib.pyplot.subplots(figsize=(9, 4.4), layout="constrained")
    title(fig, "Error by month", "WAPE. Shaded months are the sealed test period")
    months = sorted(table["month"].unique())
    for model, colour in COLOURS.items():
        rows = table[table["model"] == model].set_index("month").loc[months]
        ax.plot(months, rows["wape"] * 100, color=colour, lw=2, marker="o", ms=5, label=NAMES[model])
    test = table.loc[table["test"], "month"]
    if len(test):
        ax.axvspan(months.index(test.min()) - 0.5, len(months) - 0.5, color="#f4f4f4", zorder=0)
    style(ax)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.tick_params(colors=MUTED)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter("{x:.0f}%")
    fig.legend(frameon=False, fontsize=9, ncols=3, loc="upper right")
    save_figure(fig, path)


def evaluate(root: Path, data_dir: Path, period: str, label: str, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)

    def save(table: pd.DataFrame, name: str) -> pd.DataFrame:
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.6g")
        return table

    clusters = json.loads((root / "protocol/zone_clusters.json").read_text(encoding="utf-8"))["clusters"]
    clusters = {int(z): c for z, c in clusters.items()}
    lookup = pd.read_csv(data_dir / "raw/taxi_zone_lookup.csv").rename(columns={"LocationID": "zone_id"})
    zones = lookup[["zone_id", "Zone", "Borough"]].rename(columns=str.lower).drop_duplicates("zone_id")
    zones = zones[zones["zone_id"].isin(clusters)].assign(cluster=lambda t: t["zone_id"].map(clusters))
    zones["cluster_name"] = [CLUSTER_NAMES[c] for c in zones["cluster"]]

    def read(name: str) -> pd.DataFrame:
        df = add_groups(load_predictions(data_dir / "forecast" / name).replace({"model": SHORT}))
        return df.merge(zones, on="zone_id", how="left")

    df = read(period)
    overall = save(add_improvement(summarise(df, ["model"]), []).merge(intervals(df), on="model"), "overall")
    groups = {
        "month": ["month"],
        "hour": ["pickup_hour"],
        "day_type": ["day_type"],
        "period": ["period"],
        "zone": ["zone_id", "zone", "borough", "cluster_name"],
        "cluster": ["cluster", "cluster_name"],
        "cluster_and_period": ["cluster", "cluster_name", "period"],
        "day": ["pickup_date"],
    }
    tables = {
        name: save(add_improvement(summarise(df, ["model", *by]), by), f"by_{name}") for name, by in groups.items()
    }
    best = overall[overall["model"].isin(BASELINES)].nsmallest(1, "mae")["model"].iloc[0]
    pairs = [(MODEL, BASELINE), (MODEL, RIVAL), (RIVAL, BASELINE)]
    pairs += [(MODEL, best)] if best != BASELINE else []
    tests = [{"part": "all zones"} | bootstrap_difference(df, *p, REPEATS, SEED) for p in pairs]
    tests += [
        {"part": name} | bootstrap_difference(df[df["cluster_name"] == name], MODEL, reference, REPEATS, SEED)
        for name in CLUSTER_NAMES
        for reference in (BASELINE, RIVAL)
    ]
    save(pd.DataFrame(tests), "comparisons")
    save(costs(data_dir / "forecast" / period), "costs")

    months = tables["month"].assign(test=period == "final")
    if period != "validation":
        earlier = read("validation")
        by_month = add_improvement(summarise(earlier, ["model", "month"]), ["month"]).assign(test=False)
        months = pd.concat([by_month, months])
        both = pd.concat([summarise(earlier, ["model"]).assign(period="validation"), overall.assign(period=period)])
        save(both[["period", "model", "mae", "rmse", "wape", "bias_share", "negative_share"]], "against_validation")
    chart_models(overall, out / "model_error.png", label)
    chart_all_months(months, out / "month_error.png")
    chart_lines(tables["hour"], "pickup_hour", "Error by hour of day", f"WAPE, {label}", out / "hour_error.png")
    chart_zones(tables["zone"], MODEL, out / "zone_improvement.png", label)
    chart_days(tables["day"], MODEL, out / "daily_error.png", BASELINE)
    chart_errors(tables["cluster"], out / "cluster_error.png", label)


def cluster_stability(root: Path, data_dir: Path, period: str, out: Path) -> None:
    """The frozen groups against the new months: a fresh clustering of each, and the nearest frozen centre."""
    frozen = json.loads((root / "protocol/zone_clusters.json").read_text(encoding="utf-8"))
    runs = pd.read_csv(data_dir / f"zones/{period}_runs.csv", dtype={"labels": str})
    totals = load_totals(data_dir / f"zones/{period}_totals.npz")
    labels = np.array([frozen["clusters"][str(z)] for z in totals.zones])
    rows = []
    for name in runs["period"].unique():
        fresh = best_labels(runs, frozen["method"], name, frozen["k"])
        chosen = runs[runs["period"] == name]
        rows.append(
            {
                "period": name,
                "ari": adjusted_rand(labels, fresh),
                "silhouette": chosen.loc[chosen["cost"].round(8).idxmin(), "silhouette"],
                "group_sizes": " ".join(map(str, sorted(np.bincount(fresh)))),
            }
        )
    pd.DataFrame(rows).to_csv(out / "cluster_agreement.csv", index=False, float_format="%.6g")
    tracked = track_zones(totals, labels)
    new = [i for i, m in enumerate(totals.months) if m in set(runs["period"])]
    names = pd.read_csv(data_dir / "raw/taxi_zone_lookup.csv").drop_duplicates("LocationID").set_index("LocationID")
    table = pd.DataFrame({"zone_id": totals.zones, "zone": [names.loc[z, "Zone"] for z in totals.zones]})
    table["cluster_name"] = [CLUSTER_NAMES[c] for c in labels]
    for i in new:
        table[totals.months[i]] = [CLUSTER_NAMES[c] for c in tracked[i]]
    table["months_in_own_cluster"] = (tracked[new] == labels).sum(axis=0)
    table.to_csv(out / "cluster_tracking.csv", index=False)
