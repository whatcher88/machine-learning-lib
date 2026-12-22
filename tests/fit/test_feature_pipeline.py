from dataclasses import replace

import pandas as pd
import pytest

from machine_learning_lib import Batch, Predictions
from machine_learning_lib.pipeline import build_pipeline, load_pipeline
from machine_learning_lib.training import Trainer
from machine_learning_lib.types import ComponentSpec, PipelineSpec, PreprocessorSpec


@pytest.fixture
def mixed():
    X = pd.DataFrame(
        {
            "price": [1.0, 2.0, None, 3.0, 10.0, 99.0],
            "city": ["A", "A", None, "B", "B", "C"],
            "size": pd.Categorical(["M", None, "L", "M", "L", "L"], categories=["L", "M", "XL"]),
            "count": [1, 3, 6, 4, 8, 9],
        },
        index=list("abcdef"),
    )
    return Batch(X, pd.Series([0, 1, 0, 1, 0, 1], index=X.index))


@pytest.fixture
def recipe():
    return PipelineSpec(
        ComponentSpec("logistic_regression"),
        preprocessors=(
            PreprocessorSpec(
                ("price",), (ComponentSpec("imputer"), ComponentSpec("standard_scaler"))
            ),
            PreprocessorSpec(("city", "size"), (ComponentSpec("one_hot_encoder"),)),
        ),
    )


def test_fold_only_mixed_features_and_reload(
    mixed, recipe, example_request, memory_files, monkeypatch
):
    train = mixed
    original = train.X.copy()
    model = build_pipeline(recipe)
    fit = model.estimator.fit

    def inspect_fit(batch, *, context):
        assert batch.keys.tolist() == list("abcde")
        assert batch.X.loc["c", "price"] == pytest.approx(
            (3 - 118 / 6) / pd.Series([1, 2, 3, 3, 10, 99]).std(ddof=0)
        )
        assert context.schema.vocabularies == {"city": ("A", "B", "C"), "size": ("L", "M")}
        assert tuple(batch.X.columns) == context.schema.generated_names
        assert batch.X["count"].equals(train.X.loc[batch.keys, "count"])
        return fit(batch, context=context)

    monkeypatch.setattr(model.estimator, "fit", inspect_fit)
    Trainer(replace(example_request.trainer, train_filters=("count < 9",))).fit_in_place(model, train)
    pd.testing.assert_frame_equal(train.X, original)
    test = train.X.iloc[:2].copy()
    test["price"] = [1e9, None]
    test["city"] = ["unseen", None]
    test["size"] = ["XL", "L"]
    transformed = model.transform(test)
    city = [name for name, src in model.input_schema.source_columns.items() if src == "city"]
    assert transformed[city].sum(axis=1).tolist() == [0, 1]
    assert transformed.loc["b", "price"] == model.transform(train.X).loc["c", "price"]
    expected = model.predict(test)
    assert isinstance(expected, Predictions)
    model.save(memory_files)
    restored = load_pipeline(memory_files)
    assert restored.input_schema == model.input_schema
    pd.testing.assert_frame_equal(restored.transform(test), transformed, check_exact=True)
    pd.testing.assert_frame_equal(restored.predict(test).fields, expected.fields, check_exact=True)
    # The model picks its own columns by name, whatever else the table holds.
    wider = test.assign(units=[3, 4], store="1").iloc[:, ::-1]
    pd.testing.assert_frame_equal(restored.predict(wider).fields, expected.fields, check_exact=True)
    with pytest.raises(ValueError, match="Missing features.*count"):
        restored.predict(wider.drop(columns="count"))
    with pytest.raises(ValueError, match="types"):
        restored.predict(wider.assign(price=["a", "b"]))
    with pytest.raises(ValueError, match="context"):
        restored.predict(test, context=pd.DataFrame({"units": [1, 2]}, index=test.index))


def test_unprocessed_categories_rejected_early(mixed, example_request):
    model = build_pipeline(PipelineSpec(example_request.pipeline.estimator))
    with pytest.raises(ValueError, match="categorical.*city"):
        Trainer(example_request.trainer).fit_in_place(model, mixed)


def test_native_categories_freeze_observed_levels(mixed):
    from machine_learning_lib.pipeline.columns import ColumnTransformer

    transformer = ColumnTransformer((), categorical=True)
    features = transformer.fit_transform(mixed.X, mixed.y)
    assert list(features["size"].cat.categories) == ["L", "M"]
    unseen = mixed.X.iloc[:1].assign(city="new", size="XL")
    observed = transformer.transform(unseen)
    assert observed[["city", "size"]].isna().all().all()
    assert list(observed["city"].cat.categories) == ["A", "B", "C"]


def test_preprocessor_row_order_checked(mixed, recipe, example_request, monkeypatch):
    model = build_pipeline(recipe)
    monkeypatch.setattr(model.preprocessors[0].steps[0], "transform", lambda X: X.iloc[::-1])
    with pytest.raises(ValueError, match="keys"):
        Trainer(example_request.trainer).fit_in_place(model, mixed)
