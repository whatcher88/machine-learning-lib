"""Recipe settings must survive the same validation as the built-in fixture."""

import pytest
import yaml

from machine_learning_lib.config import ConfigError


def _recipe(project, **fields):
    name = "example.options"
    template = {"extends": "base.yaml", "model_name": name, "profile": "local", **fields}
    (project.templates / f"{name}.yaml").write_text(yaml.safe_dump(template))
    return name


def test_grouped_data_and_output_defaults(project):
    model = _recipe(
        project,
        dataset={
            "split": {
                "method": "grouped",
                "validation_start": None,
                "group_column": "shop",
                "seed": 18,
                "validation_size": 0.2,
            },
            "source": {
                "name": "duckdb",
                "parameters": {"database": "source.db", "relation": "items"},
            },
        },
        trainer={"filters": {"train": ["eligible == 1"], "eval": ["volume > 0"]}},
        tasks={"train": {"outputs": {"feature_importance": True, "training_history": True}}},
    )
    request = project.resolve(model)
    assert request.dataset.uri == project.root / "source.db"
    assert request.dataset.group_column == "shop"
    assert request.dataset.split_seed == 18
    assert request.dataset.validation_size == 0.2
    assert request.dataset.eval_filters == ("volume > 0",)
    assert request.trainer.train_filters == ("eligible == 1",)
    assert request.options.outputs["feature_importance"] == {
        "method": "native",
        "top_k": None,
        "scope": "selected",
    }
    assert request.options.outputs["training_history"] == "selected"


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"dataset": {"scoring_weight_column": "cost"}}, "Does not support scoring weights"),
        ({"trainer": {"calibration_days": 4}}, "calibration window"),
        ({"trainer": {"correction_days": 4}}, "correction window"),
        ({"trainer": {"inner_validation_days": 4}}, "does not support stopping"),
        ({"tasks": {"train": {"outputs": {"segments": True}}}}, "evaluation.segments"),
        (
            {
                "dataset": {
                    "source": {
                        "name": "duckdb",
                        "parameters": {"database": "d", "relation": "t", "read_only": False},
                    }
                }
            },
            "read-only",
        ),
    ],
)
def test_invalid_local_options_fail_before_fit(project, fields, message):
    model = _recipe(project, **fields)
    with pytest.raises(ConfigError, match=message):
        project.resolve(model)
    assert not project.results_path.exists()


def test_frozen_evaluation_cannot_request_fit_outputs(project):
    model = _recipe(project, tasks={"evaluate": {"outputs": {"feature_importance": True}}})
    with pytest.raises(ConfigError, match="fit diagnostics"):
        project.resolve(model, task="evaluate")


def test_segments_default_on_and_explicit_opt_out(project):
    model = _recipe(
        project,
        evaluation={"segments": {"Visits": {"Repeat": "visits > 1", "Any": "visits > 0"}}},
        tasks={"evaluate": {"outputs": {"segments": False}}},
    )
    trained = project.resolve(model)
    assert trained.options.outputs["segments"]
    assert trained.segments["Visits"]["Any"] == "visits > 0"
    assert not project.resolve(model, task="evaluate").options.outputs["segments"]


def test_declared_correction_window_without_learned_stage(project):
    model = _recipe(
        project,
        pipeline={
            "postprocessors": [{"name": "expected_units", "fit_on": "correction", "window_days": 2}]
        },
    )
    with pytest.raises(ConfigError, match="learned"):
        project.resolve(model)


def test_training_policy_from_yaml(project):
    model = _recipe(
        project,
        trainer={
            "patience": 3,
            "max_epochs": 7,
            "loader": {"batch_size": 12, "shuffle": False},
            "optimization": {
                "loss": "bce_with_logits",
                "optimizer": {"name": "adamw", "lr": 0.005},
            },
        },
    )
    trainer = project.resolve(model).trainer
    assert (trainer.patience, trainer.max_epochs, trainer.batch_size, trainer.shuffle) == (
        3,
        7,
        12,
        False,
    )
    assert (trainer.loss, trainer.optimizer, trainer.learning_rate) == (
        "bce_with_logits",
        "adamw",
        0.005,
    )
