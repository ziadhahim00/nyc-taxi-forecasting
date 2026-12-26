"""Freeze the code, settings and choices of the final evaluation, and detect any later change.

`protocol/freeze.json` holds a SHA-256 of every file that can influence the final result. It is written once, before
the test months are downloaded. The test months can be processed and read only while all of these files still match.
"""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

RECORD = Path("protocol/freeze.json")
CODE = ("configs/*.toml", "src/**/*.py", "pyproject.toml", "requirements.lock", "protocol/PROTOCOL.md")
# Choices computed from data. A fresh copy of the project does not have the first one until it is rebuilt.
CHOICES = ("data/modeling_zones.json", "protocol/zone_clusters.json")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_files(root: Path) -> dict[str, str]:
    found = {p for pattern in CODE for p in root.glob(pattern)} | {root / c for c in CHOICES if (root / c).exists()}
    return {p.relative_to(root).as_posix(): _sha256(p) for p in sorted(found)}


def freeze(root: Path, holdout: tuple, evidence: dict) -> dict:
    """Write the record. Refused when one exists, or when a test month is already on disk."""
    if (root / RECORD).exists():
        raise FileExistsError("The protocol is already frozen")
    missing = [c for c in (*CHOICES, "protocol/PROTOCOL.md") if not (root / c).exists()]
    if missing:
        raise FileNotFoundError(f"Not ready to freeze: {missing}")
    first, last = holdout
    opened = [p.name for p in (root / "data").rglob("*20??-??*") if str(first) <= p.stem[-7:] <= str(last)]
    if opened:
        raise ValueError(f"Test months are already present: {sorted(opened)}")
    record = {
        "frozen_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "test_months": [str(first), str(last)],
        "files": frozen_files(root),
        "evidence": evidence,
    }
    (root / RECORD).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def changed_files(root: Path) -> list[str]:
    """Reasons why the test months must stay closed; empty when the frozen state is intact."""
    if not (root / RECORD).exists():
        return ["the evaluation protocol is not frozen yet"]
    recorded = json.loads((root / RECORD).read_text(encoding="utf-8"))["files"]
    current = frozen_files(root)
    problems = [f"{name} changed after the freeze" for name, sha in current.items() if recorded.get(name) != sha]
    return problems + [f"{n} is missing" for n in recorded if n not in current and n != CHOICES[0]]
