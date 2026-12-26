"""Time-of-day profiles: how a zone's pickups are spread over the day, separated from how many there are."""

from dataclasses import dataclass

import numpy as np
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from taxi_forecast.holidays import federal_holidays

WORKDAY, WEEKEND, HOLIDAY = 0, 1, 2


@dataclass(frozen=True)
class HourlyTotals:
    """Pickups and number of observed days, shaped (month, day group, zone, hour)."""

    months: list[str]
    zones: list[int]
    pickups: np.ndarray
    days: np.ndarray

    def window(self, months: list[str] | None = None) -> "HourlyTotals":
        """The same totals added up over some months, as a single period."""
        chosen = [i for i, m in enumerate(self.months) if months is None or m in months]
        if not chosen or (months is not None and len(chosen) != len(months)):
            raise ValueError(f"Months not available: {months}")
        label = [f"{self.months[chosen[0]]}..{self.months[chosen[-1]]}"]
        return HourlyTotals(
            label,
            self.zones,
            self.pickups[chosen].sum(axis=0, keepdims=True),
            self.days[chosen].sum(axis=0, keepdims=True),
        )


def hourly_totals(counts: DataFrame, zones: list[int], count: str, repeated: str | None = None) -> HourlyTotals:
    """Collect totals per month, day group, zone and hour.

    Unknown hours (null) count neither as pickups nor as observed days. The repeated autumn hour, marked by the column
    `repeated`, holds two hours of trips and counts half, as in forecasting. Holidays are kept apart from both groups.
    """
    first, last = counts.agg(F.min("pickup_date"), F.max("pickup_date")).first()
    holidays = sorted(d for y in range(first.year, last.year + 1) for d in federal_holidays(y))
    group = (
        F.when(F.col("pickup_date").isin(holidays), HOLIDAY)
        .when(F.weekday("pickup_date") >= 5, WEEKEND)
        .otherwise(WORKDAY)
    )
    value = F.col(count).cast("double")
    if repeated:
        value = F.when(F.col(repeated), value / 2).otherwise(value)
    rows = (
        counts.where(F.col("zone_id").isin(zones))
        .groupBy(F.date_format("pickup_date", "yyyy-MM").alias("m"), group.alias("g"), "zone_id", "pickup_hour")
        .agg(F.sum(value).alias("pickups"), F.count(value).alias("days"))
        .collect()
    )
    months = sorted({r.m for r in rows})
    shape = (len(months), 3, len(zones), 24)
    pickups, days = np.zeros(shape), np.zeros(shape)
    month_at, zone_at = {m: i for i, m in enumerate(months)}, {z: i for i, z in enumerate(zones)}
    for r in rows:
        cell = month_at[r.m], r.g, zone_at[r.zone_id], r.pickup_hour
        pickups[cell], days[cell] = r.pickups or 0, r.days
    return HourlyTotals(months, list(zones), pickups, days)


def mean_day(totals: HourlyTotals, group: int) -> np.ndarray:
    """Average pickups per hour of one day of this group: volume and timing together. Shape (zone, hour)."""
    one = totals.window()
    if (one.days[0, group] == 0).any():
        raise ValueError("An hour of the day was never observed in this window")
    return one.pickups[0, group] / one.days[0, group]


def shares(day: np.ndarray) -> np.ndarray:
    """Timing only: each row sums to 1, whatever the zone's volume."""
    total = day.sum(axis=1, keepdims=True)
    if (total == 0).any():
        raise ValueError("A zone without pickups has no time-of-day profile")
    return day / total


def split_profile(totals: HourlyTotals) -> np.ndarray:
    """48 columns: the shares of an average working day, then those of an average weekend day."""
    return np.hstack([shares(mean_day(totals, WORKDAY)), shares(mean_day(totals, WEEKEND))])


def combined_profile(totals: HourlyTotals) -> np.ndarray:
    """24 columns: shares of all pickups by hour, every day together, without separating them."""
    return shares(totals.window().pickups[0].sum(axis=0))
