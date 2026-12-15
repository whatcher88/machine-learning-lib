"""YAML-to-result examples for integration with the shared worker and store."""

from importlib.util import find_spec

from machine_learning_lib.backends.exchange import read_result, write_result
from machine_learning_lib.results import ResultStore

TASKS = """  validation_curves:
    cv: cross_validation
    parameter: pipeline.estimator.parameters.max_depth
    values: [1, 4]
    outputs: {predictions: true}
  tune:
    cv: cross_validation
    trials: 2
    search:
      pipeline.estimator.parameters.max_depth: [1, 4]
  feature_selection:
    cv: cross_validation
    min_features: 1
    step: 1
  learning_curves:
    cv: cross_validation
    fractions: [0.5, 1.0]
    report_at: 1.0
  time_learning_curves:
    cv: cross_validation
    window_days: [1, 3]
    report_at: 3
"""


def test_search_results_roundtrip_and_share_cv_scoring_identity(mixed, context, run, tmp_path):
    mixed(TASKS)
    tasks = {
        "validation_curves": "curve",
        "feature_selection": "selection",
        "learning_curves": "curve",
        "time_learning_curves": "curve",
    }
    if find_spec("optuna"):
        tasks["tune"] = "trials"
    ctx = context("cross_validation")
    project = ctx.project
    store = ResultStore(tmp_path / "results.duckdb", ctx.request.project_name)
    cv = project.plan("experiment", task="cross_validation").execution_plan(
        ctx._dataset, package_digest="example"
    )
    for name, table in tasks.items():
        ctx = context(name)
        request = ctx.request
        resolution = project.plan("experiment", task=name, request_id=request.request_id)
        plan = resolution.execution_plan(ctx._dataset, package_digest="example")
        for key in ("membership", "scoring"):
            assert plan["fingerprints"][key] == cv["fingerprints"][key]
        restored = project.restore_request(plan, package_digest="example")
        assert restored.options == request.options
        work = tmp_path / name
        work.mkdir()
        result = run(ctx)
        write_result(work, result)
        stored = store.persist(name, request, read_result(work), plan=plan)
        assert stored.selected_point == result.selected_point == stored.headline.best_point
        assert stored.headline == result.headline
        assert stored.metrics == result.metrics and stored.model_uri is None
        assert stored.table(table).selected.sum() == 1
        assert stored.table("folds").selected.sum() == 2
        assert set(stored.table("segments").point_id) == {stored.selected_point}
        if name == "validation_curves":
            assert set(stored.table("predictions").point_id) == {stored.selected_point}


def test_fixture_validation_decides_then_test_evidence_defines_headline(
    project, context, monkeypatch
):
    import json
    from dataclasses import asdict
    from pathlib import Path

    from machine_learning_lib import Report
    from machine_learning_lib.tasks import LocalTaskContext
    from machine_learning_lib.tasks.experiments.search import (
        ExperimentRunner,
        parameter_point,
    )

    fixture = Path(__file__).parents[1] / "fixtures/experiments/summaries-v1.json"
    data = json.loads(fixture.read_text())
    evidence = data["evidence"]["retry"]
    expected = next(run for run in data["runs"] if run["run_id"] == "retry")
    (project.templates / "experiment.yaml").write_text("""extends: base.yaml
model_name: experiment
profile: local
tasks:
  cross_validation: {folds: 4, splitter: stratified}
  validation_curves:
    cv: cross_validation
    parameter: pipeline.estimator.parameters.C
    values: [0.1, 1.0]
""")
    ctx = context()
    validation = iter(score for scores in evidence["validation"].values() for score in scores)
    test = iter(evidence["test"])

    def report(self, batch, predictions, *, include_segments=True):
        if include_segments:
            assert self.request.pipeline.estimator.parameters["C"] == 1.0
        return Report({"units_mae": next(test if include_segments else validation)})

    monkeypatch.setattr(LocalTaskContext, "evaluate", report)
    runner = ExperimentRunner(ctx)
    for key, value in zip(evidence["validation"], [0.1, 1.0], strict=True):
        candidate = parameter_point(ctx, {"pipeline.estimator.parameters.C": value})
        runner.run_candidate(candidate, key)
    result = runner.evaluate_selected_candidate("trials")
    assert result.metrics == expected["metrics"]
    assert result.selected_point == expected["selected_point"]
    assert asdict(result.headline) == {**expected["headline"], "comparability_key": None}


def test_typed_project_task_uses_same_option_hook(project, context, run):
    import pytest

    from machine_learning_lib.config import ConfigError

    package = project.root / "src" / "example_ml" / "tasks"
    package.mkdir()
    (package / "__init__.py").write_text("from .count import Count\n")
    (package / "count.py").write_text("""
from pydantic import PositiveInt

from machine_learning_lib import Task, TaskResult, register
from machine_learning_lib.tasks.experiments import TaskSettings


class CountOptions(TaskSettings):
    minimum_rows: PositiveInt


@register.task("count")
class Count(Task):
    options_schema = CountOptions

    def run(self, ctx):
        rows = len(ctx.training_data().train.keys)
        return TaskResult({"enough": float(rows >= ctx.options.parameters["minimum_rows"])})
""")
    path = project.templates / "experiment.yaml"
    path.write_text("""extends: base.yaml
model_name: experiment
profile: local
tasks:
  count:
    minimum_rows: 5
""")
    ctx = context("count")
    assert ctx.options.parameters == {"minimum_rows": 5}
    assert run(ctx).metrics == {"enough": 1.0}
    path.write_text(path.read_text().replace("minimum_rows: 5", "minimum_rows: 0"))
    with pytest.raises(ConfigError, match="tasks.count.minimum_rows"):
        project.resolve("experiment", task="count")


def test_missing_optuna_only_blocks_tune(mixed, project, monkeypatch):
    import pytest

    from machine_learning_lib.config import ConfigError
    from machine_learning_lib.registry import catalog

    mixed(TASKS)
    monkeypatch.setattr(
        catalog, "find_spec", lambda name: None if name == "optuna" else find_spec(name)
    )
    assert "tune" in {item.name for item in project.registry.components("task")}
    assert project.resolve("experiment", task="validation_curves").options.parameters["folds"] == 2
    with pytest.raises(ConfigError, match="requires missing dependency 'optuna'"):
        project.resolve("experiment", task="tune")
