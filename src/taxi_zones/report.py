"""Tables and charts of `reports/zones`, from the saved clusterings and forecasts.

python -m taxi_zones.report
"""

import argparse
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from taxi_forecast.metrics import add_improvement, bootstrap_difference, load_predictions, summarise
from taxi_forecast.report import GRID, INK, MUTED, OTHER, PERIOD, SHORT, add_groups
from taxi_zones.analysis import METHODS, load_totals
from taxi_zones.clustering import adjusted_rand, mean_agreement, nearest_centre
from taxi_zones.profiles import WEEKEND, WORKDAY, HourlyTotals, mean_day, shares, split_profile

METHOD, K = "split-root", 3  # the adopted grouping; the reasons are in docs/CASE_STUDY.md
NAMES = ["Daytime", "Evening", "Late night"]  # by growing share of pickups between 00:00 and 05:59
COLOURS = ["#257de0", "#f47230", "#00b894"]
WINDOW_END = "2025-12"
MODELS = ["B1", "B3", "M2", "M3"]


def digits(labels: str) -> np.ndarray:
    return np.array([int(c) for c in labels])


def best_labels(runs: pd.DataFrame, method: str, period: str, k: int) -> np.ndarray:
    chosen = runs[(runs["method"] == method) & (runs["period"] == period) & (runs["k"] == k)]
    return digits(chosen.assign(cost=chosen["cost"].round(8)).sort_values(["cost", "seed"]).iloc[0]["labels"])


def night_order(labels: np.ndarray, totals: HourlyTotals) -> np.ndarray:
    """Renumber groups by their night share, because K-Means numbers them arbitrarily."""
    profile = split_profile(totals)
    night = profile[:, :6].sum(axis=1) + profile[:, 24:30].sum(axis=1)
    order = sorted(set(labels), key=lambda c: night[labels == c].mean())
    return np.array([order.index(c) for c in labels])


def zone_silhouette(points: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Per zone, squared Euclidean distance as in Spark. Negative means closer to another group."""
    distance = ((points[:, None] - points[None]) ** 2).sum(axis=2)
    values = []
    for i, own in enumerate(labels):
        same = (labels == own) & (np.arange(len(labels)) != i)
        inside = distance[i, same].mean() if same.any() else 0.0
        outside = min(distance[i, labels == c].mean() for c in set(labels) - {own})
        values.append((outside - inside) / max(inside, outside))
    return np.array(values)


def choose_k_table(runs: pd.DataFrame, months: list[str], seasons: list[str]) -> pd.DataFrame:
    rows = []
    for method in METHODS:
        for k in sorted(runs["k"].unique()):
            seeds = runs[(runs["method"] == method) & (runs["period"] == "reference") & (runs["k"] == k)]
            groupings = [digits(x) for x in seeds["labels"]]
            best = best_labels(runs, method, "reference", k)
            retained = seeds.loc[seeds["cost"].round(8).idxmin()]
            monthly = [best_labels(runs, method, m, k) for m in months]
            rows.append(
                {
                    "method": method,
                    "k": k,
                    "silhouette_retained": retained["silhouette"],
                    "silhouette_mean": seeds["silhouette"].mean(),
                    "smallest_group": np.bincount(best).min(),
                    "seed_ari": mean_agreement(groupings),
                    "seeds_finding_best": sum(adjusted_rand(g, best) == 1 for g in groupings),
                    "second_20_seeds_ari": adjusted_rand(best, best_labels(runs, method, "reference-second-seeds", k)),
                    "month_ari": np.mean([adjusted_rand(best, m) for m in monthly]),
                    "month_ari_min": min(adjusted_rand(best, m) for m in monthly),
                    "month_pairs_ari": mean_agreement(monthly),
                    "season_ari": np.mean([adjusted_rand(best, best_labels(runs, method, s, k)) for s in seasons]),
                }
            )
    return pd.DataFrame(rows)


def track_zones(totals: HourlyTotals, labels: np.ndarray) -> np.ndarray:
    """Group of every zone in every month against the fixed reference centres. Shape (month, zone).

    Only the adopted method can be tracked like this: a square root needs no scale estimated from the data.
    """
    points = np.sqrt(split_profile(totals.window([m for m in totals.months if m <= WINDOW_END])))
    centres = np.array([points[labels == c].mean(axis=0) for c in range(labels.max() + 1)])
    if (nearest_centre(points, centres) != labels).any():
        raise ValueError("The labels are not a K-Means solution of the reference window")
    return np.array([nearest_centre(np.sqrt(split_profile(totals.window([m]))), centres) for m in totals.months])


def profile_shift(totals: HourlyTotals) -> pd.DataFrame:
    """Hellinger distance between the January-June profiles of each year, so the season is the same."""
    half = {
        y: split_profile(totals.window([m for m in totals.months if m[:4] == y and m[5:] <= "06"]))
        for y in ("2024", "2025", "2026")
    }
    table = {"zone_id": totals.zones}
    for a, b in combinations(half, 2):
        parts = [
            np.sqrt(((np.sqrt(half[a][:, s]) - np.sqrt(half[b][:, s])) ** 2).sum(axis=1) / 2)
            for s in (slice(0, 24), slice(24, 48))
        ]
        table[f"shift_{a}_{b}"] = np.mean(parts, axis=0)
    night = {y: p[:, :6].sum(axis=1) for y, p in half.items()}
    weekend_night = {y: p[:, 24:30].sum(axis=1) for y, p in half.items()}
    table |= {f"workday_night_share_{y}": v for y, v in night.items()}
    table |= {f"weekend_night_share_{y}": v for y, v in weekend_night.items()}
    return pd.DataFrame(table)


def zone_table(totals: HourlyTotals, labels: np.ndarray, tracked: np.ndarray, names: pd.DataFrame) -> pd.DataFrame:
    window = totals.window([m for m in totals.months if m <= WINDOW_END])
    work, rest = mean_day(window, WORKDAY), mean_day(window, WEEKEND)
    table = pd.DataFrame(
        {
            "zone_id": totals.zones,
            "volume_rank": range(1, len(labels) + 1),
            "cluster": labels,
            "cluster_name": [NAMES[c] for c in labels],
            "silhouette": zone_silhouette(METHODS[METHOD](window), labels),
            "workday_pickups": work.sum(axis=1),
            "weekend_pickups": rest.sum(axis=1),
            "weekend_ratio": rest.sum(axis=1) / work.sum(axis=1),
            "workday_peak_hour": work.argmax(axis=1),
            "weekend_peak_hour": rest.argmax(axis=1),
            "workday_night_share": shares(work)[:, :6].sum(axis=1),
            "weekend_night_share": shares(rest)[:, :6].sum(axis=1),
            "months_in_own_cluster": (tracked == labels).sum(axis=0),
        }
    )
    for c, name in enumerate(NAMES):
        table[f"months_{name.lower().replace(' ', '_')}"] = (tracked == c).sum(axis=0)
    return table.merge(names, on="zone_id", how="left").merge(profile_shift(totals), on="zone_id")


def pooled_errors(df: pd.DataFrame, cluster_of: dict[int, int], repeats: int = 200) -> pd.DataFrame:
    """Error of cluster totals per hour, next to totals of random groups of the same sizes."""
    zones, labels = np.array(list(cluster_of)), np.array(list(cluster_of.values()))
    rng, rows = np.random.default_rng(42), []
    for model in MODELS:
        part = df[df["model"] == model]
        cells = part.pivot(index=["pickup_date", "pickup_hour"], columns="zone_id", values=["actual", "prediction"])
        actual, predicted = cells["actual"][zones].to_numpy(), cells["prediction"][zones].to_numpy()
        error = predicted - actual

        def wape(groups, error=error, actual=actual):
            return sum(np.abs(error[:, groups == c].sum(axis=1)).sum() for c in set(groups)) / actual.sum()

        chance = [wape(rng.permutation(labels)) for _ in range(repeats)]
        rows.append(
            {
                "model": model,
                "wape_zone": np.abs(error).sum() / actual.sum(),
                "wape_cluster_total": wape(labels),
                "wape_random_groups": np.mean(chance),
                "random_low": np.quantile(chance, 0.025),
                "random_high": np.quantile(chance, 0.975),
            }
        )
    return pd.DataFrame(rows)


def _style(ax) -> None:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(OTHER)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=0.8)


def _title(fig, title: str, subtitle: str) -> None:
    fig.suptitle(f"{title}\n", x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.text(0.0105, 0.935, subtitle, fontsize=9.5, color=MUTED, va="top")


def _save(fig, path: Path) -> None:
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def chart_profiles(profile: np.ndarray, labels: np.ndarray, path: Path) -> None:
    fig, axes = plt.subplots(2, len(NAMES), figsize=(11, 5.6), sharex=True, sharey=True, layout="constrained")
    _title(fig, "When each group of zones is busy", "Share of a day's pickups in each hour. Thin lines are zones, "
           "thick lines are group means. January 2024 to December 2025")  # fmt: skip
    for row, (day, columns) in enumerate((("Working day", slice(0, 24)), ("Weekend", slice(24, 48)))):
        for c, name in enumerate(NAMES):
            ax, block = axes[row, c], profile[labels == c][:, columns] * 100
            ax.plot(block.T, color=COLOURS[c], lw=0.7, alpha=0.3)
            ax.plot(block.mean(axis=0), color=COLOURS[c], lw=2.6)
            _style(ax)
            ax.set_xticks(range(0, 24, 6))
            ax.yaxis.set_major_formatter("{x:.0f}%")
            if row == 0:
                ax.set_title(f"{name} ({(labels == c).sum()} zones)", fontsize=10.5, color=INK, loc="left")
            else:
                ax.set_xlabel("Hour of day", color=MUTED, fontsize=9)
        axes[row, 0].set_ylabel(day, color=INK, fontsize=10)
    axes[0, 0].set_ylim(bottom=0)
    axes[0, 0].yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
    _save(fig, path)


def chart_choose_k(table: pd.DataFrame, path: Path) -> None:
    rows = table[table["method"] == METHOD]
    panels = [
        ("silhouette_retained", "Silhouette of the retained run"),
        ("seed_ari", "Agreement between 20 seeds (ARI)"),
        ("month_ari", "Agreement of months with 2024-2025 (ARI)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), sharey=True, layout="constrained")
    _title(fig, "Evidence for the number of groups", "Working-day and weekend profiles. Higher is better in each panel")
    for ax, (column, label) in zip(axes, panels, strict=True):
        bars = ax.bar(rows["k"], rows[column], width=0.62, color=[COLOURS[0] if k == K else OTHER for k in rows["k"]])
        ax.bar_label(bars, fmt="%.2f", fontsize=8.5, color=INK, padding=2)
        _style(ax)
        ax.set_title(label, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("K", color=MUTED, fontsize=9)
        ax.set_xticks(rows["k"])
    axes[0].set_ylim(0, 1)
    _save(fig, path)


def chart_months(agreement: pd.DataFrame, path: Path) -> None:
    rows = agreement[agreement["kind"] == "month"]
    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    _title(fig, "Does each month give the same groups?", f"Adjusted Rand index of each month's own K={K} clustering "
           "against the 2024-2025 groups. Shaded months are outside that window")  # fmt: skip
    ax.plot(rows["period"], rows["ari"], color=COLOURS[0], lw=2, marker="o", ms=6)
    outside = (rows["period"] > WINDOW_END).to_numpy()
    if outside.any():
        ax.axvspan(outside.argmax() - 0.5, len(rows) - 0.5, color="#f4f4f4", zorder=0)
    _style(ax)
    ax.set_ylim(0, 1.05)
    ax.set_xticks(range(0, len(rows), 3), rows["period"].iloc[::3])
    _save(fig, path)


def chart_movers(table: pd.DataFrame, tracked: np.ndarray, months: list[str], path: Path) -> None:
    moved = table[table["months_in_own_cluster"] < len(months)].sort_values(
        ["cluster", "months_in_own_cluster"], ascending=[False, True]
    )
    fig, ax = plt.subplots(figsize=(10.5, 1.6 + 0.3 * len(moved)), layout="constrained")
    _title(fig, "Zones that changed group in at least one month", "Nearest 2024-2025 group centre in each month. "
           f"The other {len(table) - len(moved)} zones never changed")  # fmt: skip
    ax.imshow(tracked[:, moved.index].T, cmap=matplotlib.colors.ListedColormap(COLOURS), vmin=0, vmax=len(NAMES) - 1,
              aspect="auto", interpolation="nearest")  # fmt: skip
    ax.set_yticks(range(len(moved)), [f"{r.zone} ({r.cluster_name})" for r in moved.itertuples()])
    ax.set_xticks(range(0, len(months), 3), months[::3])
    ax.set_xticks(np.arange(-0.5, len(months)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(moved)), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="both", length=0, colors=MUTED, labelsize=9)
    ax.spines[:].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLOURS]
    fig.legend(handles, NAMES, frameon=False, ncols=3, fontsize=9, loc="outside lower right")
    _save(fig, path)


def chart_errors(table: pd.DataFrame, path: Path, period: str = PERIOD) -> None:
    colours = {"B1": "#b9b9b9", "M2": "#00b894", "M3": "#f47230"}
    fig, ax = plt.subplots(figsize=(9, 4.2), layout="constrained")
    _title(fig, "Forecast error in each group of zones", f"WAPE, {period}")
    for i, (model, colour) in enumerate(colours.items()):
        rows = table[table["model"] == model].sort_values("cluster")
        bars = ax.bar(rows["cluster"] + (i - 1) * 0.27, rows["wape"] * 100, width=0.25, color=colour, label=model)
        ax.bar_label(bars, fmt="%.1f%%", fontsize=9, color=INK, padding=2)
    _style(ax)
    ax.set_xticks(range(len(NAMES)), NAMES)
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
    ax.yaxis.set_major_formatter("{x:.0f}%")
    fig.legend(frameon=False, ncols=3, fontsize=9, loc="upper right")
    _save(fig, path)


def main() -> int:
    parser = argparse.ArgumentParser(prog="taxi-zones-report")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("reports/zones"))
    args = parser.parse_args()
    out, zones_dir = args.out, args.data_dir / "zones"
    out.mkdir(parents=True, exist_ok=True)

    def save(table: pd.DataFrame, name: str) -> pd.DataFrame:
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.6g")
        return table

    runs = pd.read_csv(zones_dir / "runs.csv", dtype={"labels": str})
    totals = load_totals(zones_dir / "hourly_totals.npz")
    seasons = [p for p in runs["period"].unique() if p.split()[-1] in ("winter", "spring", "summer", "autumn")]
    names = pd.read_csv(args.data_dir / "raw/taxi_zone_lookup.csv").rename(
        columns={"LocationID": "zone_id", "Zone": "zone", "Borough": "borough"}
    )[["zone_id", "zone", "borough"]]

    selection = save(choose_k_table(runs, totals.months, seasons), "choosing_k")
    save(runs[runs["period"] == "reference"], "kmeans_runs")
    window = totals.window([m for m in totals.months if m <= WINDOW_END])
    labels = night_order(best_labels(runs, METHOD, "reference", K), window)
    tracked = track_zones(totals, labels)
    table = zone_table(totals, labels, tracked, names.drop_duplicates("zone_id"))

    save(table, "zone_clusters")
    agreement = [
        {"period": p, "kind": kind, "ari": adjusted_rand(labels, best_labels(runs, METHOD, p, K))}
        for kind, group in (("month", totals.months), ("season", seasons))
        for p in group
    ]
    for method in METHODS:
        other = best_labels(runs, method, "reference", K)
        agreement.append({"period": "reference", "kind": f"method {method}", "ari": adjusted_rand(labels, other)})
    agreement = save(pd.DataFrame(agreement), "agreement")
    monthly = [best_labels(runs, METHOD, m, K) for m in totals.months]
    matrix = pd.DataFrame([[adjusted_rand(a, b) for b in monthly] for a in monthly], totals.months, totals.months)
    matrix.to_csv(out / "agreement_between_months.csv", float_format="%.4f")

    profile = split_profile(window)
    rows = [
        {
            "cluster": c,
            "cluster_name": NAMES[c],
            "day": day,
            "hour": h,
            "mean_share": profile[labels == c][:, o + h].mean(),
        }
        for c in range(K)
        for day, o in (("working day", 0), ("weekend", 24))
        for h in range(24)
    ]
    save(pd.DataFrame(rows), "cluster_profiles")

    forecasts = args.data_dir / "forecast"
    df = add_groups(load_predictions(forecasts / "validation").replace({"model": SHORT}))
    df = df.merge(table[["zone_id", "cluster", "cluster_name"]], on="zone_id")
    keys = ["cluster", "cluster_name"]
    errors = save(add_improvement(summarise(df, ["model", *keys]), keys), "errors_by_cluster")
    for group in ("day_type", "period", "month", "pickup_hour"):
        by = [*keys, group]
        save(add_improvement(summarise(df, ["model", *by]), by), f"errors_by_cluster_and_{group}")
    pairs = []
    for c, name in enumerate(NAMES):
        for reference in ("B1", "M2"):
            pairs.append({"cluster_name": name} | bootstrap_difference(df[df["cluster"] == c], "M3", reference))
    save(pd.DataFrame(pairs), "errors_by_cluster_bootstrap")
    save(pooled_errors(df, dict(zip(table["zone_id"], table["cluster"], strict=True))), "errors_of_cluster_totals")

    folder = forecasts / "validation-cluster"
    if folder.exists():
        everything = pd.concat([df[df["model"].isin(MODELS)], add_groups(load_predictions(folder))])
        everything = everything.drop(columns=keys).merge(table[["zone_id", *keys]], on="zone_id")
        save(add_improvement(summarise(everything, ["model"]), []), "experiment_overall")
        save(add_improvement(summarise(everything, ["model", "month"]), ["month"]), "experiment_by_month")
        save(add_improvement(summarise(everything, ["model", *keys]), keys), "experiment_by_cluster")
        tests = [("M3-cluster", "M3"), ("M3-shuffled", "M3"), ("M3-cluster", "M3-shuffled"),
                 ("M2-cluster", "M2"), ("M3", "M2-cluster")]  # fmt: skip
        save(pd.DataFrame([bootstrap_difference(everything, *t) for t in tests]), "experiment_bootstrap")

    chart_profiles(profile, labels, out / "cluster_profiles.png")
    chart_choose_k(selection, out / "choosing_k.png")
    chart_months(agreement, out / "monthly_stability.png")
    chart_movers(table, tracked, totals.months, out / "zones_that_move.png")
    chart_errors(errors, out / "cluster_errors.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
