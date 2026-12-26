"""The test months open only for the frozen code, and stay closed after any change."""

import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from taxi_final.evaluate import intervals
from taxi_pipeline import protocol
from taxi_pipeline.config import Month, SealedMonthError, load_config, month_range, refuse_sealed

PROJECT = Path(__file__).parent.parent
TEST_MONTHS = month_range(Month(2026, 7), Month(2026, 10))


@pytest.fixture
def project(tmp_path):
    """A small copy with everything the freeze needs."""
    for name in ("configs/pipeline.toml", "configs/forecast.toml", "src/taxi_forecast/models.py", "pyproject.toml",
                 "requirements.lock"):  # fmt: skip
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(PROJECT / name, tmp_path / name)
    for name in ("protocol/PROTOCOL.md", *protocol.CHOICES):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("{}", encoding="utf-8")
    return load_config(tmp_path / "configs/pipeline.toml")


def test_freeze_opens_the_test_months_only_while_nothing_changes(project):
    with pytest.raises(SealedMonthError, match="not frozen"):
        refuse_sealed(project, TEST_MONTHS)
    record = protocol.freeze(project.root, project.holdout, {})
    assert {"configs/forecast.toml", "src/taxi_forecast/models.py", *protocol.CHOICES} <= set(record["files"])
    refuse_sealed(project, TEST_MONTHS)

    model = project.root / "src/taxi_forecast/models.py"
    original = model.read_text(encoding="utf-8")
    model.write_text(original.replace("stepSize=0.1", "stepSize=0.2"), encoding="utf-8")
    with pytest.raises(SealedMonthError, match="models.py changed"):
        refuse_sealed(project, TEST_MONTHS)
    model.write_text(original, encoding="utf-8")
    refuse_sealed(project, TEST_MONTHS)

    (project.root / "src/extra.py").write_text("", encoding="utf-8")
    with pytest.raises(SealedMonthError, match="extra.py changed"):
        refuse_sealed(project, TEST_MONTHS)
    (project.root / "src/extra.py").unlink()
    (project.root / "protocol/zone_clusters.json").unlink()
    with pytest.raises(SealedMonthError, match="zone_clusters.json is missing"):
        refuse_sealed(project, TEST_MONTHS)


def test_a_fresh_copy_may_rebuild_the_zone_choice_but_not_change_it(project):
    protocol.freeze(project.root, project.holdout, {})
    choice = project.root / "data/modeling_zones.json"
    choice.unlink()
    assert protocol.changed_files(project.root) == []
    choice.write_text('{"zones": []}', encoding="utf-8")
    assert protocol.changed_files(project.root) == ["data/modeling_zones.json changed after the freeze"]


def test_freeze_happens_once_and_before_the_data(project):
    late = project.root / "data/raw/yellow/yellow_tripdata_2026-07.parquet"
    late.parent.mkdir(parents=True)
    late.touch()
    with pytest.raises(ValueError, match="already present"):
        protocol.freeze(project.root, project.holdout, {})
    late.unlink()
    protocol.freeze(project.root, project.holdout, {})
    with pytest.raises(FileExistsError):
        protocol.freeze(project.root, project.holdout, {})


def test_paths_and_seal_do_not_change_the_data_digest(project):
    changed = replace(project, root=Path("/elsewhere"), holdout=(Month(2030, 1), Month(2030, 2)))
    assert changed.digest == project.digest


def test_frozen_clusters_match_the_modelling_zones():
    frozen = json.loads((PROJECT / "protocol/zone_clusters.json").read_text())
    assert (frozen["method"], frozen["k"], len(frozen["clusters"])) == ("split-root", 3, 50)
    path = PROJECT / "data/modeling_zones.json"
    if path.exists():
        zones = [str(z["zone_id"]) for z in json.loads(path.read_text())["zones"]]
        assert zones == list(frozen["clusters"])


def test_intervals_contain_the_estimate_and_shrink_to_it_for_a_constant_error():
    days = pd.date_range("2026-07-01", periods=60)
    rng = np.random.default_rng(1)
    noisy = pd.DataFrame({"model": "A", "pickup_date": days, "actual": 100.0, "prediction": rng.normal(100, 20, 60)})
    constant = noisy.assign(model="B", prediction=95.0)
    table = intervals(pd.concat([noisy, constant])).set_index("model")
    mae = (noisy["prediction"] - 100).abs().mean()
    assert table.loc["A", "mae_low"] < mae < table.loc["A", "mae_high"]
    b = table.loc["B"]
    assert (b.mae_low, b.mae_high, b.wape_low, b.bias_share_high) == pytest.approx((5, 5, 0.05, -0.05))
