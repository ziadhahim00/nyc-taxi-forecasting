"""US federal holidays, which are fixed by rule and therefore known long before any forecast day."""

from datetime import date, timedelta

MONDAY, THURSDAY = 0, 3


def _nth(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    return first + timedelta((weekday - first.weekday()) % 7 + 7 * (n - 1))


def federal_holidays(year: int) -> set[date]:
    """Actual dates, plus the weekday on which a weekend holiday is observed."""
    last_may_monday = date(year, 5, 31) - timedelta(date(year, 5, 31).weekday())
    fixed = {date(year, m, d) for m, d in ((1, 1), (6, 19), (7, 4), (11, 11), (12, 25))}
    next_new_year = date(year + 1, 1, 1)
    moving = {
        _nth(year, 1, MONDAY, 3),  # Martin Luther King Jr. Day
        _nth(year, 2, MONDAY, 3),  # Washington's Birthday
        last_may_monday,  # Memorial Day
        _nth(year, 9, MONDAY, 1),  # Labor Day
        _nth(year, 10, MONDAY, 2),  # Columbus Day
        _nth(year, 11, THURSDAY, 4),  # Thanksgiving
    }
    shift = {5: -1, 6: 1}  # Saturday is observed on Friday, Sunday on Monday
    observed = {d + timedelta(shift[d.weekday()]) for d in fixed | {next_new_year} if d.weekday() in shift}
    return fixed | moving | {d for d in observed if d.year == year}
