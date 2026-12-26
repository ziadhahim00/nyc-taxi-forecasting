"""Typed settings and the Month value every stage is parameterised by."""

import hashlib
import json
import re
import tomllib
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path

from taxi_pipeline import protocol


@dataclass(frozen=True, order=True)
class Month:
    year: int
    month: int

    @classmethod
    def parse(cls, text: str) -> "Month":
        if not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", text):
            raise ValueError(f"Month must look like 2024-01, got {text!r}")
        return cls(int(text[:4]), int(text[5:]))

    def __str__(self) -> str:
        return f"{self.year:04d}-{self.month:02d}"

    @property
    def start(self) -> date:
        return date(self.year, self.month, 1)

    @property
    def end(self) -> date:
        """First day of the next month (exclusive bound)."""
        return date(self.year + self.month // 12, self.month % 12 + 1, 1)

    @property
    def days(self) -> list[date]:
        return [self.start + timedelta(d) for d in range((self.end - self.start).days)]

    @property
    def next(self) -> "Month":
        return Month(self.end.year, self.end.month)

    @property
    def partition(self) -> str:
        return f"year={self.year:04d}/month={self.month:02d}"


def month_range(first: Month, last: Month) -> list[Month]:
    """Months from first to last, both included."""
    months = []
    while first <= last:
        months.append(first)
        first = first.next
    return months


@dataclass(frozen=True)
class SparkSettings:
    master: str
    driver_memory: str
    shuffle_partitions: int
    required_java: int


@dataclass(frozen=True)
class Config:
    root: Path
    data_dir: Path
    trip_url: str
    lookup_url: str
    excluded_zones: tuple[int, ...]
    local_timezone: str
    max_rejected_share: float
    accepted_missing_days: tuple[str, ...]
    holdout: tuple[Month, Month]
    zone_window: tuple[Month, Month]
    zone_count: int
    spark: SparkSettings

    @property
    def digest(self) -> str:
        """Hash of the settings that can change the published data (not paths or Spark resources)."""
        settings = asdict(self)
        for irrelevant in (
            "root",
            "data_dir",
            "spark",
            "trip_url",
            "lookup_url",
            "holdout",
            "zone_window",
            "zone_count",
        ):
            settings.pop(irrelevant)
        return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


class SealedMonthError(PermissionError):
    pass


def refuse_sealed(cfg: Config, months: list[Month]) -> None:
    """The final test months open only while every frozen file still matches the recorded protocol."""
    first, last = cfg.holdout
    sealed = [str(m) for m in months if first <= m <= last]
    if sealed:
        changed = protocol.changed_files(cfg.root)
        if changed:
            raise SealedMonthError(f"Months {sealed} belong to the sealed final test period: {'; '.join(changed)}")


def load_config(path: Path, data_dir: Path | None = None) -> Config:
    path = Path(path).resolve()
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    project_root = path.parent.parent
    return Config(
        root=project_root,
        data_dir=Path(data_dir).resolve() if data_dir else project_root / raw["paths"]["data_dir"],
        excluded_zones=tuple(raw["cleaning"]["excluded_zones"]),
        local_timezone=raw["cleaning"]["local_timezone"],
        max_rejected_share=raw["quality"]["max_rejected_share"],
        accepted_missing_days=tuple(raw["quality"]["accepted_missing_days"]),
        holdout=(Month.parse(raw["holdout"]["first"]), Month.parse(raw["holdout"]["last"])),
        zone_window=(Month.parse(raw["modeling_zones"]["first"]), Month.parse(raw["modeling_zones"]["last"])),
        zone_count=raw["modeling_zones"]["count"],
        spark=SparkSettings(**raw["spark"]),
        **raw["source"],
    )
