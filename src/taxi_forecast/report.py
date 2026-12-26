"""Turn saved predictions into the comparison tables and charts of `reports/validation`.

    python -m taxi_forecast.report

Needs the predictions of `development` and `validation`, and optionally their `-strict` counterparts.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from taxi_forecast.holidays import federal_holidays
from taxi_forecast.metrics import add_improvement, bootstrap_difference, load_predictions, summarise
from taxi_forecast.models import BASELINES

SHORT = {"M1-interactions": "M1", "M2-interactions": "M2", "M3-depth7": "M3"}
NAMES = {
    "B0": "B0 zone-hour mean",
    "B1": "B1 zone-hour-weekday mean",
    "B2": "B2 same hour last week",
    "B3": "B3 four-week mean",
    "M1": "M1 linear regression",
    "M2": "M2 Poisson regression",
    "M3": "M3 boosted trees",
}
# The same model has the same colour in every chart.
PERIOD = "January to June 2026"
COLOURS = {"B1": "#257de0", "M3": "#f47230", "M2": "#00b894"}
INK, MUTED, GRID, OTHER = "#191919", "#666666", "#e6e6e6", "#b9b9b9"


def add_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Add the groups used in the error analysis. Peaks are fixed hours of working days."""
    day = df["pickup_date"]
    holidays = pd.to_datetime(sorted(d for y in day.dt.year.unique() for d in federal_holidays(int(y))))
    df["day_type"] = "working day"
    df.loc[day.dt.day_of_week >= 5, "day_type"] = "weekend"
    df.loc[day.isin(holidays), "day_type"] = "holiday"
    working, hour = df["day_type"] == "working day", df["pickup_hour"]
    df["period"] = "other hours"
    df.loc[hour < 6, "period"] = "night 00-05"
    df.loc[working & hour.between(7, 9), "period"] = "morning peak 07-09"
    df.loc[working & hour.between(16, 19), "period"] = "evening peak 16-19"
    df["month"] = day.dt.strftime("%Y-%m")
    return df


def _axes(title: str, subtitle: str, size=(9, 4.6)):
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
    ax.set_title(subtitle, loc="left", fontsize=9.5, color=MUTED, pad=10)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(OTHER)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.set_axisbelow(True)
    return fig, ax


def _save(fig, path: Path) -> None:
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def chart_overall(table: pd.DataFrame, path: Path, period: str = PERIOD) -> None:
    rows = table.sort_values("mae", ascending=False)
    fig, ax = _axes("Average error of each model", f"MAE in pickups per zone and hour, {period}")
    bars = ax.barh(
        [NAMES[m] for m in rows["model"]], rows["mae"], height=0.6, color=[COLOURS.get(m, OTHER) for m in rows["model"]]
    )
    ax.bar_label(bars, fmt="%.1f", padding=4, color=INK, fontsize=9)
    ax.xaxis.set_visible(False)
    ax.spines["bottom"].set_visible(False)
    _save(fig, path)


def chart_lines(table: pd.DataFrame, x: str, title: str, subtitle: str, path: Path) -> None:
    fig, ax = _axes(title, subtitle)
    for model, colour in COLOURS.items():
        rows = table[table["model"] == model].sort_values(x)
        ax.plot(rows[x], rows["wape"] * 100, color=colour, lw=2, marker="o", ms=5, label=NAMES[model])
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter("{x:.0f}%")
    if x == "pickup_hour":
        ax.set_xticks(range(0, 24, 2))
        ax.set_xlabel("Hour of day", color=MUTED, fontsize=9)
    ax.legend(frameon=False, fontsize=9, ncols=3, loc="lower right", bbox_to_anchor=(1, 1))
    _save(fig, path)


def chart_zones(table: pd.DataFrame, champion: str, path: Path, period: str = PERIOD) -> None:
    rows = table[table["model"] == champion].sort_values("mae_improvement")
    labels = [f"{r.zone} ({r.zone_id})" for r in rows.itertuples()]
    fig, ax = _axes(
        f"{NAMES[champion]} against the best baseline of each zone",
        f"Reduction in MAE, {period}. Below zero the baseline is better",
        size=(9, 10.5),
    )
    colours = [COLOURS[champion] if v > 0 else OTHER for v in rows["mae_improvement"]]
    ax.hlines(labels, 0, rows["mae_improvement"] * 100, color=GRID, lw=2)
    ax.scatter(rows["mae_improvement"] * 100, labels, s=42, color=colours, zorder=3)
    ax.axvline(0, color=MUTED, lw=1)
    ax.xaxis.set_major_formatter("{x:.0f}%")
    ax.margins(y=0.01)
    ax.tick_params(axis="y", labelsize=8)
    _save(fig, path)


def chart_days(daily: pd.DataFrame, champion: str, path: Path, baseline: str = "B1") -> None:
    fig, ax = _axes("Error on each day", "MAE in pickups per zone and hour. Labels mark the four worst days")
    for model in (baseline, champion):
        rows = daily[daily["model"] == model].sort_values("pickup_date")
        ax.plot(rows["pickup_date"], rows["mae"], color=COLOURS[model], lw=2 if model == champion else 1.3,
                label=NAMES[model])  # fmt: skip
    for r in daily[daily["model"] == champion].nlargest(4, "mae").itertuples():
        ax.annotate(f"{r.pickup_date:%d %b}", (r.pickup_date, r.mae), xytext=(6, 4), textcoords="offset points",
                    fontsize=8.5, color=INK)  # fmt: skip
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %Y"))
    ax.legend(frameon=False, fontsize=9, ncols=2, loc="lower right", bbox_to_anchor=(1, 1))
    _save(fig, path)


def costs(folder: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(folder.glob("*/costs.json")):
        cost = pd.DataFrame(json.loads(path.read_text(encoding="utf-8")))
        peak = path.with_name("peak_rss_mb")
        rows.append(
            {
                "model": path.parent.name,
                "fits": len(cost),
                "fit_s_median": cost["fit_s"].median(),
                "fit_s_min": cost["fit_s"].min(),
                "fit_s_max": cost["fit_s"].max(),
                "predict_month_s_median": cost["predict_s"].median(),
                "peak_rss_mb": int(peak.read_text()) if peak.exists() else None,
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(prog="taxi-forecast-report")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("reports/validation"))
    parser.add_argument("--champion", default="M3")
    args = parser.parse_args()
    forecasts, out = args.data_dir / "forecast", args.out
    out.mkdir(parents=True, exist_ok=True)

    def save(table: pd.DataFrame, name: str) -> pd.DataFrame:
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.6g")
        return table

    development = load_predictions(forecasts / "development")
    save(add_improvement(summarise(development, ["model"]), []), "development_overall")
    save(add_improvement(summarise(development, ["model", "origin"]), ["origin"]), "development_by_month")

    df = add_groups(load_predictions(forecasts / "validation").replace({"model": SHORT}))
    names = pd.read_csv(args.data_dir / "raw/taxi_zone_lookup.csv").rename(columns={"LocationID": "zone_id"})
    df = df.merge(names[["zone_id", "Zone", "Borough"]].rename(columns=str.lower).drop_duplicates("zone_id"), "left")
    overall = save(add_improvement(summarise(df, ["model"]), []), "validation_overall")
    groups = {
        "month": ["month"],
        "hour": ["pickup_hour"],
        "day_type": ["day_type"],
        "period": ["period"],
        "zone": ["zone_id", "zone", "borough"],
        "day": ["pickup_date"],
    }
    tables = {
        name: save(add_improvement(summarise(df, ["model", *by]), by), f"validation_by_{name}")
        for name, by in groups.items()
    }
    best = overall[overall["model"].isin(BASELINES)].nsmallest(1, "mae")["model"].iloc[0]
    others = [m for m in ("M1", "M2", "M3") if m != args.champion]
    pairs = [(m, best) for m in ("M1", "M2", "M3")] + [(args.champion, m) for m in others]
    save(pd.DataFrame([bootstrap_difference(df, *p) for p in pairs]), "validation_bootstrap")
    save(costs(forecasts / "validation"), "costs")

    strict = []
    for period in ("development", "validation"):
        folder = forecasts / f"{period}-strict"
        if folder.exists():
            ours = load_predictions(forecasts / period).assign(target="adjusted")
            theirs = load_predictions(folder).assign(target="strict")
            both = pd.concat([ours[ours["model"].isin(theirs["model"].unique())], theirs]).replace({"model": SHORT})
            strict.append(add_improvement(summarise(both, ["model", "target", "origin"]), ["target", "origin"]))
    if strict:
        save(pd.concat(strict), "sensitivity_by_month")

    chart_overall(overall, out / "model_error.png")
    chart_lines(tables["month"], "month", "Error by month", "WAPE, rolling-origin validation", out / "month_error.png")
    chart_lines(tables["hour"], "pickup_hour", "Error by hour of day", f"WAPE, {PERIOD}",
                out / "hour_error.png")  # fmt: skip
    chart_zones(tables["zone"], args.champion, out / "zone_improvement.png")
    chart_days(tables["day"], args.champion, out / "daily_error.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
