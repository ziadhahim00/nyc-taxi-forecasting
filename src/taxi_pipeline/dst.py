"""Local wall-clock hours that do not exist, or happen twice, in a month."""

from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

from taxi_pipeline.config import Month

LocalHour = tuple[date, int]


def dst_hours(month: Month, timezone: str) -> tuple[set[LocalHour], set[LocalHour]]:
    """Return (nonexistent, repeated) local hours, found by walking the month in UTC."""
    zone = ZoneInfo(timezone)
    seen: dict[LocalHour, int] = {}
    moment = datetime.combine(month.start, datetime.min.time(), UTC) - timedelta(days=1)
    stop = datetime.combine(month.end, datetime.min.time(), UTC) + timedelta(days=1)
    while moment < stop:
        local = moment.astimezone(zone)
        seen[(local.date(), local.hour)] = seen.get((local.date(), local.hour), 0) + 1
        moment += timedelta(hours=1)
    hours = [(day, hour) for day in month.days for hour in range(24)]
    return {h for h in hours if h not in seen}, {h for h in hours if seen.get(h, 0) > 1}
