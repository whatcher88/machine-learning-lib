"""Independently scope training measurements and selected-point scoring details."""

from importlib.util import find_spec

import pytest

from machine_learning_lib.backends.exchange import read_result, write_result

GRID = """  validation_curves:
    cv: cross_validation
    parameter: pipeline.estimator.parameters.max_depth
    values: [1, 3, 6]"""


@pytest.mark.parametrize("problem", ["regression", "binary"])
def test_cv_outputs_do_not_leak_into_search(mixed, context, run, problem, tmp_path):
    mixed(GRID + "\n    outputs: {segments: false}", problem=problem)
    result = run(context())
    assert set(result.tables) == {"curve", "folds"}
    assert not result.diagnostics["unselected_folds"]
    points = result.tables["curve"]
    order = ["validation/mae", "validation/r2"]
    ascending = [True, False]
    if problem == "binary":
        order = ["validation/roc_auc", "validation/binary_log_loss"]
        ascending = [False, True]
    ordered = points.sort_values(order, ascending=ascending)
    assert result.selected_point == ordered.iloc[0].point_id
    write_result(tmp_path, result)
    restored = read_result(tmp_path)
    assert restored.headline == result.headline and restored.metrics == result.metrics
    assert restored.tables["folds"].equals(result.tables["folds"])


@pytest.mark.parametrize("scope", ["all", "selected"])
def test_top_k_is_per_fit(mixed, context, run, scope):
    mixed(
        GRID
        + f"""
    outputs:
      feature_importance: {{method: native, top_k: 2, scope: {scope}}}
"""
    )
    result = run(context())
    importance = result.tables["feature_importance"]
    expected = set(result.tables["curve"].point_id) if scope == "all" else {result.selected_point}
    assert set(importance.point_id) == expected
    assert importance.groupby(["point_id", "fold"])["rank"].apply(list).tolist() == [[1, 2]] * (
        len(expected) * 2
    )
    assert set(result.tables["segments"].point_id) == {result.selected_point}
    assert "training_history" not in result.tables and "predictions" not in result.tables


@pytest.mark.skipif(find_spec("catboost") is None, reason="optional CatBoost")
@pytest.mark.parametrize("history, importance", [("all", "selected"), ("true", "all")])
def test_real_history_and_importance_scopes(mixed, context, run, history, importance):
    mixed(
        GRID.replace("max_depth", "depth")
        + f"""
    outputs:
      training_history: {history}
      feature_importance: {{scope: {importance}, top_k: 1}}
      predictions: true
""",
        problem="binary",
        estimator="catboost_classifier",
        params="iterations: 6",
        extra_trainer="inner_validation_days: 1",
    )
    result = run(context())
    all_points = set(result.tables["curve"].point_id)
    for table, scope in [("training_history", history), ("feature_importance", importance)]:
        details = result.tables[table]
        expected = all_points if scope == "all" else {result.selected_point}
        assert set(details.point_id) == expected
        assert details.groupby("point_id").fold.nunique().eq(2).all()
    assert set(result.tables["training_history"].split) == {"train", "stopping"}
    assert set(result.tables["predictions"].point_id) == {result.selected_point}
    assert set(result.tables["segments"].point_id) == {result.selected_point}


def test_only_the_split_settings_are_borrowed(mixed, project):
    path = mixed(GRID)
    path.write_text(path.read_text().replace("training_history: all", "training_history: typo"))
    options = project.resolve("experiment", task="validation_curves").options
    assert options.parameters["folds"] == 2
    assert options.outputs == {"segments": True}
