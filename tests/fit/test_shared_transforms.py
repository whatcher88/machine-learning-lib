"""Training-only vocabulary and typed imputation shared across tabular recipes."""

import pandas as pd
import pytest

from machine_learning_lib import Batch
from machine_learning_lib.pipeline import build_pipeline, load_pipeline
from machine_learning_lib.pipeline.preprocessors import ConstantImputer, RareCategories
from machine_learning_lib.training import Trainer
from machine_learning_lib.types import ComponentSpec, PipelineSpec, PreprocessorSpec


def test_constant_and_category_steps_round_trip(example_request, memory_files):
    features = pd.DataFrame(
        {
            "branch": pd.Categorical(
                ["B", "A", "A", "C", None, "B"], categories=["A", "B", "C", "future"]
            ),
            "price": pd.array([1, 2, None, 4, 5, 6], dtype="Int64"),
            "flag": pd.array([True, None, True, False, None, True], dtype="boolean"),
        },
        index=list("bceafd"),
    )
    data = Batch(features, pd.Series([0, 1, 0, 1, 1, 0], index=features.index))
    before = features.copy()

    def fill(value):
        return ComponentSpec("constant_imputer", {"value": value})

    spec = PipelineSpec(
        ComponentSpec("logistic_regression"),
        preprocessors=(
            PreprocessorSpec(("price",), (fill(-1),)),
            PreprocessorSpec(("flag",), (fill(0),)),
            PreprocessorSpec(
                ("branch",),
                (
                    fill("unknown"),
                    ComponentSpec("rare_categories", {"min_count": 2}),
                    ComponentSpec("ordinal_encoder"),
                ),
            ),
        ),
    )
    pipeline = build_pipeline(spec)
    Trainer(example_request.trainer).fit_in_place(pipeline, data)
    pd.testing.assert_frame_equal(features, before)
    transformed = pipeline.transform(features)
    assert transformed.price.tolist() == [1, 2, -1, 4, 5, 6]
    assert transformed.flag.tolist() == [True, False, True, False, False, True]
    assert transformed.branch.iloc[3] == transformed.branch.iloc[4]
    levels = pipeline.input_schema.vocabularies["branch"]
    assert set(levels) == {"A", "B", "__rare__"}
    test = features.iloc[:3].copy()
    test["branch"] = ["future", "C", "A"]
    encoded = pipeline.transform(test)
    assert encoded.branch.tolist() == [1, levels.index("__rare__") + 2, levels.index("A") + 2]
    pipeline.save(memory_files)
    reloaded = load_pipeline(memory_files)
    pd.testing.assert_frame_equal(reloaded.transform(test), encoded, check_exact=True)
    pd.testing.assert_frame_equal(
        reloaded.predict(test).fields, pipeline.predict(test).fields, check_exact=True
    )


def test_missing_unseen_and_observed_ordinal_levels():
    from machine_learning_lib.pipeline.preprocessors import OrdinalEncoder

    x = pd.DataFrame({"code": [42, 13, None]})
    encoder = OrdinalEncoder().fit(x, None)
    assert encoder.transform(pd.DataFrame({"code": [None, 99, 42, 13]})).code.tolist() == [
        0,
        1,
        3,
        2,
    ]


def test_rare_categories_keep_missing_and_unseen_separate():
    x = pd.DataFrame({"city": ["A", "A", "B", None]})
    grouper = RareCategories(min_count=2).fit(x, None)
    actual = grouper.transform(pd.DataFrame({"city": ["B", None, "new", "A"]}))
    assert actual.city.dropna().tolist() == ["__rare__", "new", "A"]
    assert pd.isna(actual.city[1])
    with pytest.raises(ValueError, match="reserved"):
        grouper.transform(pd.DataFrame({"city": ["__rare__"]}))


@pytest.mark.parametrize(
    "series,constant",
    [
        (pd.Series([1, 2]), "unknown"),
        (pd.Series(["A", "B"]), -1),
        (pd.Series([True, False]), 3),
        (pd.Series([1, 2]), float("inf")),
    ],
)
def test_invalid_fill_is_rejected_before_prediction(series, constant):
    with pytest.raises(ValueError, match="constant"):
        ConstantImputer(constant).fit(series.to_frame("x"), None)
