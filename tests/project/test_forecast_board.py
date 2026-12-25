"""Two forecasts from different data files share a leaderboard when their test rows match."""

import pandas as pd
import pytest

from machine_learning_lib.config import open_project
from machine_learning_lib.data import load_dataset
from machine_learning_lib.ranking import freeze, scoring_fingerprint
from machine_learning_lib.registry import Registry

CONFIG = """
schema_version: 1
model_name: {name}
profile: local
problem: regression
dataset:
  source: {{uri: {name}.parquet}}
  features: {features}
  context: [day, item, main, stocked]
pipeline:
  estimator: {estimator}
trainer: {{seed: 1, strategy: {{optimize: {optimize}}}}}
evaluation:
  metrics:
    - name: unit_forecast
      parameters: {{date: day, product: item, main: main, populations: [stocked]}}
leaderboard: {{name: forecast}}
tasks: {{train: {{score_on: test}}}}
"""
BOARD = {"name": "forecast", "version": 1, "reference": "average", "compare": "test_rows"}


@pytest.fixture
def plan(tmp_path):
    (tmp_path / "templates").mkdir()
    (tmp_path / "mlproject.yaml").write_text(
        "project_name: demo\nprofiles: {local: {backend: local}}\n"
    )

    def resolve(name, features, estimator, *, optimize="rmse", sold=4.0, extra=0):
        rows = pd.DataFrame(
            {
                "row_id": [f"r{i}" for i in range(8 + extra)],
                "partition": ["test"] * 4 + ["train"] * (4 + extra),
                "label": [sold, 0.0, 2.0, 5.0] + [float(i) for i in range(4 + extra)],
                "day": pd.Timestamp("2026-08-31"),
                "item": ["a", "b"] * (4 + extra // 2),
                "main": True,
                "stocked": [True, False] * (4 + extra // 2),
                **{f: [float(i) for i in range(8 + extra)] for f in features},
            }
        )
        rows.to_parquet(tmp_path / f"{name}.parquet")
        text = CONFIG.format(
            name=name, features=features, estimator=estimator, optimize=optimize
        )
        (tmp_path / f"templates/{name}.yaml").write_text(text)
        resolution = open_project(tmp_path).plan(name, task="train", request_id=name)
        data = load_dataset(resolution.request.dataset)
        found = resolution.execution_plan(data)
        assert scoring_fingerprint(found, data.scoring_data("test")) == (
            found["fingerprints"]["scoring"]
        )
        return found

    return resolve


FINISHED = "{name: finished_forecast}"
TRAINED = "{name: catboost_regressor, parameters: {loss_function: tweedie, variance_power: 1.3}}"


def test_a_finished_forecast_and_a_trained_model_share_a_board(plan):
    pytest.importorskip("catboost")
    board = freeze(BOARD, plan("average", ["average"], FINISHED))
    model = plan("model", ["price", "stock"], TRAINED, extra=6)
    assert model["snapshot"] != plan("average", ["average"], FINISHED)["snapshot"]
    assert board.matches(model)
    assert board.matches({**model, "package_digest": "a-later-build"})
    assert not board.matches(plan("other_answer", ["average"], FINISHED, sold=3.0))
    assert board.decisions == (("rmse", "min"),)


def test_unused_new_settings_stay_out_of_the_plan(plan):
    """A setting in the plan changes its identity, so old leaderboards would refuse new runs."""
    pytest.importorskip("catboost")
    old = {"iterations", "depth", "learning_rate", "eval_metric", "loss_function"}
    text = "{name: catboost_regressor, parameters: {iterations: 200, loss_function: mae%s}}"
    found = plan("old", ["price"], text % "")["pipeline"]["estimator"]
    assert set(found["parameters"]) == old
    found = plan("new", ["price"], text % ", log_target: true")["pipeline"]["estimator"]
    assert set(found["parameters"]) == {*old, "log_target"}
    correction = Registry().lookup("postprocessor", "unit_bias")
    old = {"group_by", "min_rows", "fallback", "observed_field", "input_field", "output_field"}
    assert set(correction.settings({"prior_units": 0.0})) == old
    assert set(correction.settings({"prior_units": 300.0})) == {*old, "prior_units"}


def test_catboost_settings_are_checked_before_a_run_starts(plan):
    pytest.importorskip("catboost")
    with pytest.raises(ValueError, match="between 1 and 2"):
        plan("wrong", ["price"], TRAINED.replace("1.3", "5.0"))


def test_a_total_cannot_decide_the_ranking(plan):
    with pytest.raises(ValueError, match="no better side"):
        plan("average", ["average"], FINISHED, optimize="total_vs_sales")
