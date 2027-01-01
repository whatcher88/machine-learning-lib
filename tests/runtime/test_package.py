"""A package joins the main number of each model with a formula, on the rows it is given."""

import numpy as np
import pandas as pd
import pytest

import machine_learning_lib as ml
from machine_learning_lib.pipeline.estimators.sklearn import (
    LinearRegression,
    LogisticRegression,
    RandomForestClassifier,
)
from machine_learning_lib.runtime.package import Package, read_join
from machine_learning_lib.types import FeatureSchema, Predictions, PredictionSchema

CUTOFFS = "where(chance < sells_from, 0, where(size < regression_from, size, max(units, 0)))"


def made_up(n, seed):
    """Rows where the chance crosses 0.4, sizes 4 and 5 occur and some regressions are negative."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "stock": rng.integers(0, 4, n).astype(float),
            "sold_before": rng.integers(0, 11, n).astype(float),
            "price": rng.uniform(0, 100, n).round(1),
            "noise": rng.normal(size=n),
        },
        index=pd.Index([f"r{i:03d}" for i in rng.permutation(n)], name="row_id"),
    )
    likely = 1 / (1 + np.exp(-(0.8 * frame.sold_before - 3 + 0.5 * (frame.stock > 0))))
    frame["sold"] = (rng.random(n) < likely).astype(int)
    frame["size"] = (1 + frame.sold_before // 2).clip(upper=5).astype(int)
    frame["units"] = frame.sold_before - 0.15 * frame.price + rng.normal(scale=0.2, size=n)
    return frame


def fitted(problem, estimator, frame, features, label):
    pipeline = ml.Pipeline(problem=problem, estimator=estimator)
    return ml.Trainer(seed=7).fit(pipeline, ml.Batch(frame[features], frame[label])).pipeline


@pytest.fixture(scope="module")
def rows():
    return made_up(90, seed=2).drop(columns=["sold", "size", "units"])


@pytest.fixture(scope="module")
def models(rows):
    train = made_up(240, seed=1)
    result = {
        "chance": fitted("binary", LogisticRegression(), train, ["stock", "sold_before"], "sold"),
        "size": fitted(
            ml.MulticlassClassification(classes=[1, 2, 3, 4, 5]),
            RandomForestClassifier(n_estimators=10),
            train,
            ["sold_before"],
            "size",
        ),
        "units": fitted(
            "regression", LinearRegression(), train, ["sold_before", "price"], "units"
        ),
    }
    # The comparisons with the project's code mean nothing unless every branch is taken.
    parts = project_parts(result, rows)
    assert parts["chance"].min() < 0.4 < 0.6 < parts["chance"].max()
    assert {2, 4, 5} <= set(parts["class"].dropna())
    assert (parts.loc[parts["class"] >= 4, "units"] < 0).any()
    return result


def project_join(parts, sells_from, regression_from):
    """join() of the retail project that first joined its models with its own code."""
    units = parts["class"].where(parts["class"] < regression_from, parts["units"].clip(lower=0))
    return units.mask(parts["chance"] < sells_from, 0)


def project_parts(models, rows):
    """predict() of the same file: the last two models skip the rows below the lowest cutoff."""
    parts = pd.DataFrame(index=rows.index)
    parts["chance"] = models["chance"].predict(rows[["stock", "sold_before"]]).probability
    kept = rows[parts["chance"] >= 0.4]
    scores = models["size"].predict(kept[["sold_before"]]).probabilities
    parts["class"] = scores.idxmax(axis=1).astype(int)
    parts["units"] = models["units"].predict(kept[["sold_before", "price"]]).value
    return parts


class StandIn:
    """What a package needs from a model, with a made-up answer."""

    def __init__(self, answer, *, problem="regression", field="value", context=()):
        names = ("sold_before",)
        self.answer = answer
        self.input_schema = FeatureSchema(
            names, dict.fromkeys(names, "numeric"), names, {name: name for name in names}
        )
        self.output_schema = PredictionSchema(problem, (field,))
        self.schema = {"inference_context": tuple(context)}
        self.contexts = []

    def predict(self, X, *, context=None):
        self.contexts.append(context)
        return Predictions(self.answer(X))


def constant(field, number):
    return lambda X: pd.DataFrame({field: number}, index=X.index)


def test_one_model(models, rows):
    out = Package(models={"units": models["units"]}).predict(rows)
    assert list(out.fields) == ["units", "value"]
    expected = models["units"].predict(rows[["sold_before", "price"]]).value
    pd.testing.assert_series_equal(out.value, expected, check_names=False)


def test_two_models_match_the_project(models, rows):
    package = Package(
        models={"chance": models["chance"], "units": models["units"]},
        join="chance * max(units, 1)",
    )
    chance = models["chance"].predict(rows[["stock", "sold_before"]]).probability
    units = models["units"].predict(rows[["sold_before", "price"]]).value
    out = package.predict(rows)
    pd.testing.assert_series_equal(out.value, chance * units.clip(lower=1), check_names=False)
    assert out.fields.index.equals(rows.index)


@pytest.mark.parametrize(("sells_from", "regression_from"), [(0.4, 4), (0.4, 5), (0.6, 4)])
def test_three_models_match_the_project(models, rows, sells_from, regression_from):
    package = Package(models=models, join={
        "formula": CUTOFFS,
        "parameters": {"sells_from": sells_from, "regression_from": regression_from},
    })
    out = package.predict(rows)
    assert list(out.fields) == ["chance", "size", "units", "value"]
    expected = project_join(project_parts(models, rows), sells_from, regression_from)
    pd.testing.assert_series_equal(out.value, expected.astype(float), check_names=False)


def three(models, **options):
    join = {"formula": CUTOFFS, "parameters": {"sells_from": 0.4, "regression_from": 4}}
    return Package(models=models, join=join, **options)


def test_parts_do_not_change_the_numbers(models, rows):
    whole = three(models).predict(rows).fields
    in_parts = three(models, rows_per_part=7).predict(rows).fields
    # A model may round the last digit another way when it gets fewer rows at once.
    pd.testing.assert_frame_equal(in_parts, whole, check_exact=False, rtol=1e-12, atol=1e-12)


def test_columns_are_taken_by_name(models, rows):
    package = three(models)
    pd.testing.assert_frame_equal(
        package.predict(rows[rows.columns[::-1]]).fields, package.predict(rows).fields
    )
    with pytest.raises(ValueError, match="price"):
        package.predict(rows.drop(columns="price"))


def test_inputs_and_output_schema(models):
    package = three(models)
    assert package.inputs == ("stock", "sold_before", "price")
    assert package.output_schema.problem == "regression"
    assert package.output_schema.fields == ("chance", "size", "units", "value")
    assert list(package.models) == ["chance", "size", "units"]
    assert package.formula.source == CUTOFFS
    assert package.parameters == {"sells_from": 0.4, "regression_from": 4.0}


def test_no_rows(models, rows):
    out = three(models).predict(rows.iloc[:0])
    assert list(out.fields) == ["chance", "size", "units", "value"]
    assert len(out.fields) == 0


def text_classes(rows):
    frame = made_up(60, seed=3)
    frame["level"] = np.take(["low", "mid", "high"], frame["size"] % 3)
    return fitted(
        ml.MulticlassClassification(classes=["low", "mid", "high"]),
        RandomForestClassifier(n_estimators=5),
        frame,
        ["sold_before"],
        "level",
    )


CASES = {
    "no models": (lambda m: {"models": {}}, "model"),
    "the name value": (lambda m: {"models": {"value": m["units"]}}, "value"),
    "the name of a function": (lambda m: {"models": {"max": m["units"]}}, "max"),
    "a name with a space": (lambda m: {"models": {"my model": m["units"]}}, "my model"),
    "a parameter named like a model": (
        lambda m: {
            "models": {"units": m["units"]},
            "join": {"formula": "units * units", "parameters": {"units": 2}},
        },
        "units",
    ),
    "a name that is no model": (
        lambda m: {"models": {"chance": m["chance"]}, "join": "chance * unit"},
        "unit",
    ),
    "a parameter that is not used": (
        lambda m: {
            "models": {"units": m["units"]},
            "join": {"formula": "units", "parameters": {"limit": 3}},
        },
        "limit",
    ),
    "a parameter that is not a number": (
        lambda m: {
            "models": {"units": m["units"]},
            "join": {"formula": "units * factor", "parameters": {"factor": float("nan")}},
        },
        "factor",
    ),
    "a parameter that is true": (
        lambda m: {
            "models": {"units": m["units"]},
            "join": {"formula": "units * factor", "parameters": {"factor": True}},
        },
        "factor",
    ),
    "a formula with no model": (
        lambda m: {"models": {"units": m["units"]}, "join": "1 + 1"},
        "model",
    ),
    "a join that is not a formula": (
        lambda m: {"models": {"units": m["units"]}, "join": {"name": "x"}},
        "name",
    ),
    "two models and no join": (
        lambda m: {"models": {"chance": m["chance"], "units": m["units"]}},
        "join",
    ),
    "parts of no rows": (
        lambda m: {"models": {"units": m["units"]}, "rows_per_part": 0},
        "rows_per_part",
    ),
    "a model that is not fitted": (
        lambda m: {
            "models": {"fresh": ml.Pipeline(problem="regression", estimator=LinearRegression())}
        },
        "fresh",
    ),
    "classes that are not numbers": (
        lambda m: {"models": {"level": text_classes(m)}},
        "level",
    ),
    "a binary model with no chance": (
        lambda m: {"models": {"flag": StandIn(None, problem="binary", field="score")}},
        "flag",
    ),
}


@pytest.mark.parametrize("case", CASES)
def test_names_are_checked_when_the_package_is_made(models, case):
    options, message = CASES[case]
    with pytest.raises(ValueError, match=message):
        Package(**options(models))


def test_a_missing_number_stops_the_run(models, rows):
    def one_missing(X):
        numbers = np.full(len(X), 0.9)
        numbers[0] = np.nan
        return pd.DataFrame({"probability": numbers}, index=X.index)

    hidden = Package(
        models={"chance": StandIn(one_missing, problem="binary", field="probability"),
                "units": models["units"]},
        join="where(chance < 0.4, 0, units)",
    )
    with pytest.raises(ValueError, match="chance"):
        hidden.predict(rows)
    divided = Package(
        models={"chance": models["chance"], "units": models["units"]},
        join="units / (chance - chance)",
    )
    with pytest.raises(ValueError, match="value"):
        divided.predict(rows)


def test_a_division_by_zero_inside_a_formula_stops_the_run(rows):
    package = Package(
        models={"units": StandIn(constant("value", 3.0)), "stock": StandIn(constant("value", 0.0))},
        join="where(units / stock < 2, 0, units)",
    )
    with pytest.raises(ValueError, match="value"):
        package.predict(rows)


def test_a_model_that_cannot_forecast_is_named(models, rows):
    package = Package(
        models={"chance": models["chance"], "units": models["units"]}, join="chance * units"
    )
    with pytest.raises(ValueError, match="'units'.*price"):
        package.predict(rows.drop(columns="price"))

    def refuses(X):
        raise ValueError("no forecast today")

    with pytest.raises(ValueError, match="'broken'.*no forecast today"):
        Package(models={"broken": StandIn(refuses)}).predict(rows)


def test_keys_must_come_back_in_order(rows):
    package = Package(models={"units": StandIn(lambda X: constant("value", 1.0)(X).iloc[::-1])})
    with pytest.raises(ValueError, match="units"):
        package.predict(rows)


def test_context_goes_only_to_the_models_that_ask(rows):
    asks = StandIn(constant("value", 2.0), context=("region",))
    plain = StandIn(constant("value", 3.0))
    package = Package(models={"asks": asks, "plain": plain}, join="asks + plain", rows_per_part=50)
    context = pd.DataFrame({"region": "north", "other": 1}, index=rows.index)
    out = package.predict(rows, context=context)
    assert out.value.eq(5.0).all()
    assert [list(seen) for seen in asks.contexts] == [["region"], ["region"]]
    assert asks.contexts[1].index.equals(rows.index[50:])
    assert plain.contexts == [None, None]
    with pytest.raises(ValueError, match="region"):
        package.predict(rows)
    with pytest.raises(ValueError, match="region"):
        package.predict(rows, context=context[["other"]])


def test_closing_leaves_the_models_it_was_given(models, rows):
    with Package(models={"units": models["units"]}) as package:
        first = package.predict(rows).value
    pd.testing.assert_series_equal(package.predict(rows).value, first)


@pytest.mark.parametrize("parameters", [[0.4], "abc", 3])
def test_parameters_must_be_a_mapping(models, parameters):
    with pytest.raises(ValueError, match="parameters"):
        Package(
            models={"units": models["units"]},
            join={"formula": "units * k", "parameters": parameters},
        )


def test_numpy_numbers_are_numbers(models):
    package = Package(
        models={"units": models["units"]},
        join={"formula": "units * k", "parameters": {"k": np.float64(2)}},
    )
    assert package.parameters == {"k": 2.0}


def test_a_regression_on_another_scale_is_refused():
    train = made_up(60, seed=4)
    logs = fitted(ml.Regression(scale="log"), LinearRegression(), train, ["sold_before"], "units")
    with pytest.raises(ValueError, match="'logs'.*log"):
        Package(models={"logs": logs})


def test_a_package_can_close_the_models_it_was_given():
    closed = []
    model = StandIn(constant("value", 1.0))
    model.close = lambda: closed.append(True)
    with Package(models={"units": model}, close_models=True):
        pass
    assert closed == [True]


def test_read_join_needs_no_model():
    formula, parameters = read_join(
        ("chance", "units"), {"formula": "chance * k", "parameters": {"k": 2}}
    )
    assert formula.source == "chance * k"
    assert parameters == {"k": 2.0}
    with pytest.raises(ValueError, match="unit"):
        read_join(("chance",), "chance * unit")


def test_a_model_that_learns_on_a_log_scale_gives_units():
    pytest.importorskip("catboost")
    from machine_learning_lib.pipeline.estimators.catboost import CatBoostRegressor

    train = made_up(240, seed=5)
    train["units"] = train["units"].clip(lower=0)
    logs = fitted(
        "regression",
        CatBoostRegressor(iterations=20, log_target=True),
        train,
        ["sold_before", "price"],
        "units",
    )
    assert logs.output_schema.scale == "original"
    rows = made_up(60, seed=6)
    out = Package(models={"units": logs}).predict(rows)
    own = logs.predict(rows[["sold_before", "price"]]).value
    pd.testing.assert_series_equal(out.value, own, check_names=False)
    # A model that still answered in logarithms would be far below the units it learned from.
    assert 0.5 < out.value.mean() / train["units"].mean() < 2
