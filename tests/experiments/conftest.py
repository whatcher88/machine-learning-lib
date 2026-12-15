"""Exercise the experiment hooks against real templates in temporary projects."""

import sys

import pytest

from machine_learning_lib.config import open_project
from machine_learning_lib.config._resolve import Selection
from machine_learning_lib.data import load_dataset
from machine_learning_lib.registry import catalog
from machine_learning_lib.tasks import LocalTaskContext
from machine_learning_lib.tasks.experiments import (
    experiment_dataset,
    resolve_experiment_options,
    uses_task_settings,
)


@pytest.fixture
def project(example_project, monkeypatch):
    monkeypatch.syspath_prepend(str(example_project / "src"))
    before = set(sys.modules)
    # The shared dispatcher is owned by integration. Model its two config hooks here.
    monkeypatch.setitem(catalog._MODULES, "task", ("tasks.experiments",))
    original = Selection.options

    def options(self, task, *, segments=None):
        entry = self.select("task", "task", task)
        if uses_task_settings(entry):
            return resolve_experiment_options(self.document, entry, self.registry)
        return original(self, task, segments=segments)

    monkeypatch.setattr(Selection, "options", options)
    try:
        yield open_project(example_project)
    finally:
        for name in set(sys.modules) - before:
            if name.split(".")[0] == "example_ml":
                del sys.modules[name]


@pytest.fixture
def context(project):
    def build(task="validation_curves", model="experiment"):
        request = project.resolve(model, task=task)
        policy = request.trainer
        dataset = load_dataset(
            experiment_dataset(request),
            registry=project.registry,
            cv=request.options.parameters
            if task == "cross_validation"
            or request.options.parameters.get("cv") == "cross_validation"
            else None,
            train_filters=policy.train_filters,
            gap_days=policy.gap_days,
            inner_validation_days=policy.inner_validation_days,
            calibration_days=policy.calibration_days,
            correction_days=policy.correction_days,
        )
        return LocalTaskContext(project, request, dataset)

    return build


@pytest.fixture
def run():
    def execute(ctx):
        return ctx.project.registry.lookup("task", ctx.request.task).create().run(ctx)

    return execute


@pytest.fixture
def mixed(project):
    """Write a temporary mixed-feature recipe with a known signal and held-out categories."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(141)
    n = 14 * 20
    signal = rng.normal(size=n)
    frame = pd.DataFrame(
        {
            "id": np.arange(n),
            "day": pd.date_range("2026-01-01", periods=14).repeat(20).date,
            "signal": signal,
            "noise": rng.normal(size=n),
            "channel": rng.choice(["app", "web", None], n),
            "weight": rng.integers(1, 4, n),
            "units": 5 + 2 * signal + rng.normal(scale=0.25, size=n),
            "converted": (signal + rng.normal(scale=0.3, size=n) > 0).astype(int),
        }
    )
    frame.loc[frame.id >= 260, "channel"] = "new"
    frame.to_parquet(project.root / "data" / "mixed.parquet", index=False)

    def write(
        tasks,
        *,
        problem="regression",
        estimator="random_forest",
        params="n_estimators: 8",
        extra_trainer="",
    ):
        binary = problem == "binary"
        path = project.templates / "experiment.yaml"
        path.write_text(f"""extends: base.yaml
model_name: experiment
profile: local
problem: {problem}
dataset:
  source: {{name: parquet, uri: data/mixed.parquet}}
  features: [signal, noise, channel]
  label: {{condition: null, column: {"converted" if binary else "units"}, horizon_days: 0}}
  context: []
pipeline:
  estimator: {{name: {estimator}, parameters: {{{params}}}}}
  preprocessors:
    - columns: [signal, noise]
      steps: [{{name: standard_scaler}}]
    - columns: [channel]
      steps: [{{name: one_hot_encoder}}]
  postprocessors: []
trainer:
  strategy: {
            (
                "{optimize: roc_auc, direction: max, tie_break: [binary_log_loss]}"
                if binary
                else "{optimize: mae, direction: min, tie_break: [r2]}"
            )
        }
  {extra_trainer}
evaluation:
  metrics: {"[{name: roc_auc}, {name: binary_log_loss}]" if binary else "[{name: mae}, {name: r2}]"}
  segments: [channel]
  weight_by: weight
tasks:
  cross_validation:
    splitter: forward_time
    folds: 2
    outputs: {{predictions: true, feature_importance: true, training_history: all}}
{tasks}
""")
        return path

    return write
