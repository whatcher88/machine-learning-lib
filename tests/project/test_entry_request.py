"""The request of an entry is built from the leaderboard of its folder and its saved models."""

import json
import re

import pandas as pd
import pytest
import yaml

from pydantic import TypeAdapter

from machine_learning_lib.backends.execution import execute_task
from machine_learning_lib.backends.planning import bind_board, task_dataset
from machine_learning_lib.config import ConfigError, open_project
from machine_learning_lib.config._identity import request_body
from machine_learning_lib.ranking import Reference, exclusion
from machine_learning_lib.runtime.package import Package
from machine_learning_lib.types import (
    ComponentSpec, FeatureSchema, Predictions, PredictionSchema, ResolvedRequest, TaskOptions,
)

SETTINGS = "project_name: final\ntemplates: configs\nprofiles: {local: {backend: local}}\n"
ROWS = pd.DataFrame(
    {
        "row_id": ["a1", "a2", "v1", "v2", "t1", "t2", "t3", "t4"],
        "part": ["train"] * 2 + ["validation"] * 2 + ["test"] * 4,
        "units": [1.0, 1.0, 2.0, 0.0, 4.0, 0.0, 6.0, 2.0],
        "flat": [1.0] * 8,
        "stock": [1, 1, 1, 1, 5, 5, 0, 5],
        "sold_before": [1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 5.0, 2.0],
        "price": [9.0, 9.0, 9.0, 9.0, 8.0, 9.0, 7.0, 9.0],
    }
)
SOURCE = {"uri": "rows.parquet", "test": "part == 'test'", "validation": "part == 'validation'"}
BOARD = {
    "name": "forecast", "version": 1, "reference": "flat",
    "dataset": {
        "source": SOURCE, "key": ["row_id"], "label": {"definition": "units", "dtype": "float"},
    },
    "metrics": {"where": "stock > 0", "primary": "rmse", "auxiliary": ["bias"]},
}
FLAT = {
    "model_name": "flat", "profile": "local", "problem": "regression",
    "dataset": {
        "source": {**SOURCE, "train": "part == 'train'"}, "key": ["row_id"], "features": ["flat"],
        "label": {"definition": "units", "dtype": "float"},
    },
    "pipeline": {"estimator": {"name": "finished_forecast"}}, "trainer": {"seed": 1},
}
A, B, P = "a" * 64, "b" * 64, "c" * 64
PACKAGE = {
    "kind": "package", "name": "c", "version": 1, "sha256": P,
    "models": [
        {"name": "chance", "sha256": A, "project": "weekly", "run": "train-a1"},
        {"name": "units", "sha256": B, "project": "weekly", "run": "train-b2"},
    ],
    "join": {"formula": "chance * max(units, 1)", "parameters": {}},
}
ONE = {
    "kind": "model", "name": "weekly/train-b2", "version": None, "sha256": B,
    "models": [{"name": None, "sha256": B, "project": "weekly", "run": "train-b2"}], "join": None,
}


def schema(problem, field, *names, context=()):
    outputs = {"problem": problem, "fields": [field], "classes": [], "positive_class": None}
    outputs |= {"units": None, "scale": "original"}
    inputs = {"names": list(names)}
    return {"inputs": inputs, "inference_context": list(context), "outputs": outputs}


SCHEMAS = {
    A: schema("binary", "probability", "sold_before", "price"),
    B: schema("regression", "value", "price", "sold_before"),
}


class StandIn:
    """What a package needs from a model, with a made-up answer."""

    def __init__(self, answer, names, *, problem="regression", field="value"):
        self.answer, self.field = answer, field
        self.input_schema = FeatureSchema(
            names, dict.fromkeys(names, "numeric"), names, {name: name for name in names}
        )
        self.output_schema = PredictionSchema(problem, (field,))
        self.schema = {"inference_context": ()}

    def predict(self, X, *, context=None):
        return Predictions(pd.DataFrame({self.field: self.answer(X)}, index=X.index))


def models(units=lambda X: X["sold_before"]):
    half = StandIn(lambda X: 0.5, ("sold_before", "price"), problem="binary", field="probability")
    return {"chance": half, "units": StandIn(units, ("price", "sold_before"))}


@pytest.fixture
def final(tmp_path, monkeypatch):
    monkeypatch.delenv("ML_PROJECT", raising=False)
    root = tmp_path / "final"
    (root / "configs").mkdir(parents=True)
    (root / "mlproject.yaml").write_text(SETTINGS)
    (root / "leaderboard.yaml").write_text(yaml.safe_dump(BOARD))
    (root / "configs/flat.yaml").write_text(yaml.safe_dump(FLAT))
    ROWS.to_parquet(root / "rows.parquet", index=False)
    return root


def entered(root, entry=PACKAGE, predictor=None, *, score_on="test"):
    """Plan and run an entry in this process: its plan, its result and its scoring evidence."""
    project = open_project(root)
    resolution = project.entry_plan(entry, SCHEMAS, score_on=score_on, request_id="one")
    data = task_dataset(project, resolution.request)
    plan = resolution.execution_plan(data)
    bind_board(project, resolution, plan, None, None)
    predictor = predictor or Package(models=models(), join=PACKAGE["join"])
    result, evidence = execute_task(project, resolution.request, data, plan, predictor=predictor)
    return plan, result, evidence


def test_the_request_of_a_package_comes_from_the_leaderboard_and_the_models(final):
    project = open_project(final)
    request = project.entry_plan(PACKAGE, SCHEMAS, request_id="one").request
    assert (request.task, request.model_name, request.problem) == ("evaluate", "c", "regression")
    assert request.board == project.scoring_board("regression")
    data = request.dataset
    assert (data.source, str(data.uri)) == ("parquet", str(final / "rows.parquet"))
    assert (data.key, data.features) == (("row_id",), ("sold_before", "price"))
    assert (data.label_definition, data.label_dtype) == ("units", "float")
    assert (data.test_period, data.validation_condition) == (SOURCE["test"], SOURCE["validation"])
    assert (data.split_method, data.context, data.filters) == ("source", (), ())
    spec = ComponentSpec("package", {"name": "c", "version": 1, "sha256": P})
    assert request.pipeline.estimator == spec
    assert (request.trainer.optimize, request.trainer.direction) == ("rmse", "min")
    assert [metric.name for metric in request.evaluation] == ["rmse", "bias"]
    assert request.options == TaskOptions(score_on="test", outputs={"predictions": True})
    assert (request.profile, request.backend) == ("local", "local")


def test_the_request_of_one_model_has_its_own_problem_and_inputs(final):
    request = open_project(final).entry_plan(ONE, SCHEMAS, request_id="one").request
    assert (request.model_name, request.problem) == ("weekly/train-b2", "regression")
    assert request.dataset.features == ("price", "sold_before")
    spec = ComponentSpec("model", {"project": "weekly", "run": "train-b2", "sha256": B})
    assert request.pipeline.estimator == spec


def test_one_classification_model_has_the_target_of_a_config_of_the_folder(final):
    classes = {"problem": "binary", "fields": ["probability"], "classes": [False, True]}
    outputs = {**classes, "positive_class": True, "units": None, "scale": "original"}
    schemas = {B: {"inputs": {"names": ["price"]}, "inference_context": [], "outputs": outputs}}
    request = open_project(final).entry_plan(ONE, schemas, request_id="one").request
    # The classes stay in the model, as for a config whose label is a definition.
    pipeline = request.pipeline
    assert (request.problem, pipeline.classes, pipeline.positive_class) == ("binary", (), None)
    assert (pipeline.units, pipeline.scale) == (None, "original")
    # The parent reads the plan back strictly, and true or false is no text and no number.
    payload = json.dumps(request_body(request), default=str)
    assert TypeAdapter(ResolvedRequest).validate_json(payload, strict=True).pipeline == pipeline


def test_one_model_on_another_scale_is_refused(final):
    outputs = {**SCHEMAS[B]["outputs"], "scale": "log"}
    on_log = {B: {**SCHEMAS[B], "outputs": outputs}}
    message = "The model weekly/train-b2 predicts on the scale 'log'"
    with pytest.raises(ConfigError, match=re.escape(message)):
        open_project(final).entry_plan(ONE, on_log, request_id="one")


def test_a_package_is_scored_by_the_leaderboard_and_can_be_ranked(final):
    plan, result, evidence = entered(final)
    # value is 0.5 * max(sold_before, 1): 1.5, 0.5, 2.5 and 1.0 against 4, 0, 6 and 2.
    # The third row has no stock, so three rows count, with errors -2.5, 0.5 and -1.0.
    # bias is the sum of the errors over the sum of the answer: -3.0 / 6.0.
    expected = {"test/rmse": pytest.approx(2.5**0.5), "test/bias": pytest.approx(-0.5)}
    assert result.metrics == expected
    assert result.diagnostics["counts"] == {"rows": 4, "counted_rows": 3}
    assert list(result.tables["predictions"]) == ["chance", "units", "value"]
    assert result.tables["predictions"].index.tolist() == ["t1", "t2", "t3", "t4"]
    reference = Reference.model_validate_json(json.dumps(plan["ranking_reference"]))
    assert evidence == (plan["fingerprints"]["scoring"],) == (reference.scoring,)
    assert exclusion(reference, plan, result, scoring_fingerprints=evidence) is None


def test_one_model_is_scored_on_its_own_number(final):
    plan, result, evidence = entered(final, ONE, models()["units"])
    # value is sold_before: 3, 1 and 2 against 4, 0 and 2 on the three rows that count.
    assert result.metrics["test/rmse"] == pytest.approx((2 / 3) ** 0.5)
    assert list(result.tables["predictions"]) == ["value"]
    reference = Reference.model_validate_json(json.dumps(plan["ranking_reference"]))
    assert exclusion(reference, plan, result, scoring_fingerprints=evidence) is None


def test_an_entry_has_the_two_fingerprints_of_a_config_of_the_folder(final):
    project = open_project(final)
    flat = project.plan("flat", request_id="flat")
    of_config = flat.execution_plan(task_dataset(project, flat.request))["fingerprints"]
    of_entry = entered(final)[0]["fingerprints"]
    assert of_entry["evaluation"] == of_config["evaluation"]
    assert of_entry["scoring"] == of_config["scoring"]


def test_the_validation_rows_give_validation_metrics_and_no_place(final):
    plan, result, _ = entered(final, score_on="validation")
    # 1.0 and 0.5 against 2 and 0.
    rmse, bias = pytest.approx(0.625**0.5), pytest.approx(-0.25)
    assert result.metrics == {"validation/rmse": rmse, "validation/bias": bias}
    assert plan["log_to_leaderboard"] is False and "ranking_reference" not in plan


def test_a_missing_column_names_the_model_and_the_column(final):
    wide = {**SCHEMAS, B: schema("regression", "value", "price", "shelf")}
    message = "The model 'units' of the package c needs the column 'shelf'"
    with pytest.raises(ConfigError, match=re.escape(message)):
        open_project(final).entry_plan(PACKAGE, wide, request_id="one")


def test_a_model_that_reads_the_answer_is_refused(final):
    leak = {**SCHEMAS, B: schema("regression", "value", "price", "units")}
    with pytest.raises(ConfigError, match="reads the answer of the leaderboard forecast: 'units'"):
        open_project(final).entry_plan(PACKAGE, leak, request_id="one")


def test_a_row_without_a_number_stops_the_run(final):
    def some(X):
        return X["sold_before"].where(X["sold_before"] < 5)

    package = Package(models=models(some), join=PACKAGE["join"])
    with pytest.raises(ValueError, match="The model 'units' gave no number for 1 rows"):
        entered(final, PACKAGE, package)


def test_a_folder_without_a_leaderboard_of_blocks_is_refused(final):
    old = {"name": "forecast", "version": 1, "reference": "flat", "compare": "test_rows"}
    (final / "leaderboard.yaml").write_text(yaml.safe_dump(old))
    with pytest.raises(ConfigError, match="leaderboard.yaml.*metrics block"):
        open_project(final).entry_plan(PACKAGE, SCHEMAS, request_id="one")
    (final / "leaderboard.yaml").unlink()
    with pytest.raises(ConfigError, match="leaderboard.yaml"):
        open_project(final).entry_plan(PACKAGE, SCHEMAS, request_id="one")


def test_validation_needs_validation_rows(final):
    board = yaml.safe_load((final / "leaderboard.yaml").read_text())
    del board["dataset"]["source"]["validation"]
    (final / "leaderboard.yaml").write_text(yaml.safe_dump(board))
    with pytest.raises(ConfigError, match="forecast has no validation rows"):
        open_project(final).entry_plan(PACKAGE, SCHEMAS, score_on="validation", request_id="one")


def test_the_profile_is_a_local_one(final):
    remote = {
        "backend": "sagemaker", "region": "us-east-1", "image": "cpu",
        "role_arn": "arn:aws:iam::123456789012:role/Example", "s3_prefix": "s3://example/runs",
        "instance_type": "ml.m5.large", "instance_count": 1, "timeout_seconds": 300,
        "max_concurrent_jobs": 1,
    }
    image = {"base": "ml-cpu@sha256:" + "2" * 64, "repository": "example-cpu"}
    marker = {"project_name": "final", "templates": "configs", "images": {"cpu": image}}
    marker["profiles"] = {"remote": remote, "mac": {"backend": "local"}}
    (final / "mlproject.yaml").write_text(yaml.safe_dump(marker, sort_keys=False))
    project = open_project(final)
    assert project.entry_plan(PACKAGE, SCHEMAS, request_id="one").request.profile == "mac"
    with pytest.raises(ConfigError, match="runs on this machine"):
        project.entry_plan(PACKAGE, SCHEMAS, profile="remote", request_id="one")
    with pytest.raises(ConfigError, match=re.escape("['mac', 'remote']")):
        project.entry_plan(PACKAGE, SCHEMAS, profile="none", request_id="one")
