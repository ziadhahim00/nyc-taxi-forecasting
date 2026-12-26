from dataclasses import replace
from pathlib import Path

import pytest
from synthetic import write_lookup, write_trips

from taxi_pipeline.config import load_config
from taxi_pipeline.pipeline import run_month
from taxi_pipeline.session import create_spark

PROJECT = Path(__file__).parent.parent


@pytest.fixture(scope="session")
def spark():
    settings = replace(
        load_config(PROJECT / "configs/pipeline.toml").spark,
        master="local[2]",
        driver_memory="2g",
        shuffle_partitions=2,
    )
    session = create_spark(settings, "tests")
    yield session
    session.stop()


@pytest.fixture
def cfg(tmp_path):
    """Project settings, but a temporary folder without a frozen protocol, so the test months are sealed."""
    return replace(load_config(PROJECT / "configs/pipeline.toml", tmp_path / "data"), root=tmp_path)


@pytest.fixture
def process(spark, cfg, tmp_path):
    """Write trips to a file outside the data directory and run the month on it."""

    def run(month, trips, config=cfg, zone_type=None, **options):
        source = write_trips(tmp_path / "source.parquet", trips, zone_type)
        lookup = write_lookup(tmp_path / "lookup.csv")
        return run_month(spark, config, month, source, lookup, **options)

    return run
