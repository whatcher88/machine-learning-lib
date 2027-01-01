"""Shared samples. No project resolution, period parsing or training is needed."""

from pathlib import Path
from shutil import copytree, ignore_patterns

import pandas as pd
import pytest
import yaml
from boards import blocks, shop  # noqa: F401

from machine_learning_lib.types import (
    Batch, ComponentSpec, DatasetSpec, PipelineSpec, Predictions, ResolvedRequest,
    TaskOptions, TaskResult, TrainerSpec,
)

EXAMPLE = Path(__file__).parent / "fixtures" / "example"


@pytest.fixture
def example_project(tmp_path):
    return copytree(EXAMPLE, tmp_path / "example", ignore=ignore_patterns("__pycache__"))


@pytest.fixture
def example_request(example_project):
    """Independent expected result for Project, usable before a resolver exists."""
    return ResolvedRequest(
        request_id="request-001",
        project_name="example",
        model_name="example.baseline",
        profile="local",
        backend="local",
        resources={"workers": 1},
        components_package="example_ml",
        problem="binary",
        dataset=DatasetSpec(
            source="parquet",
            uri=example_project / "data/rows.parquet",
            key=("id",),
            features=("visits", "price"),
            context=("units",),
            label_condition="units > 0",
            horizon_days=1,
            train_period="day >= '2026-01-01' and day < '2026-01-11'",
            test_period="day >= '2026-01-11' and day < '2026-01-15'",
            split_method="time_based",
            time_col="day",
            validation_start="2026-01-07",
        ),
        pipeline=PipelineSpec(
            estimator=ComponentSpec("logistic_regression", {"C": 1.0}),
            postprocessors=(ComponentSpec("expected_units", {"units_per_sale": 2.0}),),
        ),
        trainer=TrainerSpec(seed=42, optimize="units_mae", direction="min"),
        evaluation=(ComponentSpec("unit_errors"),),
        options=TaskOptions(score_on="test", outputs={"predictions": True}),
    )


@pytest.fixture
def example_expected(example_project):
    return yaml.safe_load((example_project / "expected.yaml").read_text())


@pytest.fixture
def example_batches(example_request, example_expected):
    spec = example_request.dataset
    rows = pd.read_parquet(spec.uri).set_index(list(spec.key))
    assert rows.index.is_unique
    batches = {}
    for role, keys in example_expected["partitions"].items():
        part = rows.loc[keys]
        batches[role] = Batch(
            X=part[list(spec.features)],
            y=part["units"].gt(0).astype(int),
            context=part[list(spec.context)],
        )
    return batches


@pytest.fixture
def example_predictions(example_expected):
    frame = pd.DataFrame(example_expected["predictions"]).set_index("id")
    return Predictions(frame[["probability"]])


@pytest.fixture
def example_result(example_expected):
    return TaskResult(
        metrics={"test/units_mae": example_expected["units_mae"]},
        tables={"predictions": pd.DataFrame(example_expected["predictions"]).set_index("id")},
    )


@pytest.fixture
def sample_archive(example_project):
    return (example_project / "sample.tar.gz").read_bytes()


class MemoryFiles:
    def __init__(self):
        self.members: dict[str, bytes] = {}

    def write_bytes(self, name: str, data: bytes) -> None:
        self.members[name] = data

    def read_bytes(self, name: str) -> bytes:
        return self.members[name]


@pytest.fixture
def memory_files():
    return MemoryFiles()
