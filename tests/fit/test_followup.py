"""Sample lineage, native transformer replay and optional estimator diagnostics."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from machine_learning_lib import Batch
from machine_learning_lib.pipeline import build_pipeline, load_pipeline
from machine_learning_lib.pipeline.estimators.sklearn import SklearnEstimator
from machine_learning_lib.registry import Entry, Registry
from machine_learning_lib.training import Trainer
from machine_learning_lib.types import ComponentSpec, PipelineSpec, PreprocessorSpec


@pytest.fixture
def training():
    keys = pd.MultiIndex.from_product([["A", "B"], [1, 2, 3, 4]], names=["city", "id"])
    X = pd.DataFrame({"price": [6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0]}, index=keys)
    y = pd.Series([1, 0, 0, 0, 1, 0, 0, 0], index=keys)
    return Batch(X, y)


def test_random_over_is_reproducible_with_source_keys(example_request, training, monkeypatch):
    spec = replace(example_request.trainer, sampling=ComponentSpec("random_over"))
    pipeline = PipelineSpec(example_request.pipeline.estimator)
    seen = []
    for _ in range(2):
        model = build_pipeline(pipeline)
        fit = model.estimator.fit

        def capture(batch, *, context, delegate=fit):
            seen.append(batch)
            return delegate(batch, context=context)

        monkeypatch.setattr(model.estimator, "fit", capture)
        diagnostics = Trainer(spec).fit_in_place(model, training)
        assert diagnostics["sampling"]["seed"] == 42
        assert diagnostics["sampling"]["output"]["rows"] == 12
    batch, repeated = seen
    assert batch.keys.is_unique and batch.keys.equals(repeated.keys)
    assert batch.source_keys.equals(repeated.source_keys)
    assert batch.y.value_counts().to_dict() == {0: 6, 1: 6}
    assert batch.source_keys.index.equals(batch.keys)
    for key, original in batch.source_keys.items():
        assert batch.y.loc[key] == training.y.loc[original]
        assert batch.X.loc[key, "price"] == training.X.loc[original, "price"]
    assert len(training.X) == 8


@pytest.mark.parametrize("mode", ["aligned", "missing", "swapped", "wrong-source", "unknown"])
def test_weighted_custom_sampler_checks_alignment(mode, training, example_request, monkeypatch):
    class Aligned:
        supports_sample_weight = True

        def sample(self, batch, seed):
            order = [5, 2, 0]
            selected = batch.X.iloc[order].copy()
            keys = selected.index
            lineage = pd.Series(list(keys), index=keys)
            weights = batch.sample_weight.iloc[order]
            if mode == "missing":
                weights = None
            if mode == "swapped":
                weights = weights.iloc[::-1].set_axis(keys)
            if mode == "wrong-source":
                lineage = lineage.iloc[::-1].set_axis(keys)
            if mode == "unknown":
                lineage.iloc[1] = ("bogus", 50)
            return Batch(selected, batch.y.loc[keys], weights, source_keys=lineage)

    class Catalog(Registry):
        def lookup(self, kind, name):
            return Entry(kind, name, Aligned)

    weights = pd.Series(range(1, 9), index=training.keys)
    weighted = replace(training, sample_weight=weights)
    trainer = Trainer(
        replace(example_request.trainer, sampling=ComponentSpec("aligned")), registry=Catalog()
    )
    model = build_pipeline(PipelineSpec(example_request.pipeline.estimator))
    if mode != "aligned":
        with pytest.raises(ValueError, match="weight|source|lineage"):
            trainer.fit_in_place(model, weighted)
        return
    fit = model.estimator.fit

    def check_fit(batch, *, context):
        assert batch.sample_weight.tolist() == [6, 3, 1]
        assert batch.source_keys.tolist() == [("B", 2), ("A", 3), ("A", 1)]
        return fit(batch, context=context)

    monkeypatch.setattr(model.estimator, "fit", check_fit)
    trainer.fit_in_place(model, weighted)


def test_native_transform_reload_with_clipping(example_request, training, memory_files):
    from sklearn.preprocessing import MinMaxScaler

    spec = PipelineSpec(
        example_request.pipeline.estimator,
        preprocessors=(
            PreprocessorSpec(("price",), (ComponentSpec("min_max_scaler", {"clip": True}),)),
        ),
    )
    model = build_pipeline(spec)
    Trainer(example_request.trainer).fit_in_place(model, training)
    test = pd.DataFrame({"price": [1.0, 7.0, 11.0, 20.0]}, index=list("abcd"))
    native = MinMaxScaler(clip=True).fit(training.X)
    np.testing.assert_array_equal(model.transform(test).to_numpy(), native.transform(test))
    model.save(memory_files)
    restored = load_pipeline(memory_files)
    pd.testing.assert_frame_equal(restored.transform(test), model.transform(test), check_exact=True)
    pd.testing.assert_series_equal(
        restored.predict_proba(test), model.predict_proba(test), check_exact=True
    )


class Forest(SklearnEstimator):
    problem = "binary"
    importance_method = "impurity_decrease"

    def build_estimator(self, context):
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(n_estimators=5, random_state=context.seed)


def test_native_importance_generated_to_source_features(training, example_request):
    X = training.X.assign(region=["a", "b", "b", "a"] * 2)
    spec = PipelineSpec(
        ComponentSpec("forest"),
        preprocessors=(PreprocessorSpec(("region",), (ComponentSpec("one_hot_encoder"),)),),
    )
    model = build_pipeline(spec, estimators={"forest": Forest})
    fit = Trainer(example_request.trainer, diagnostics=frozenset({"feature_importance"})).fit_in_place(
        model,
        replace(training, X=X),
    )
    importance = fit["feature_importance"]
    assert importance.feature.tolist() == list(model.input_schema.generated_names)
    assert importance.source_feature.tolist() == ["region", "region", "region", "price"]
    assert importance.method.unique().tolist() == ["impurity_decrease"]
    assert importance.scale.unique().tolist() == ["normalized"]
    assert importance.value.sum() == pytest.approx(1.0)


def test_wrong_native_importance_length_warns_without_invalidating_fit(training, example_request):
    class Incomplete(Forest):
        def build_estimator(self, context):
            class BadForest:
                def fit(self, X, y):
                    self.feature_importances_ = np.array([1.0, 2.0])
                    self.classes_ = np.array([0, 1])

                def predict_proba(self, X):
                    return np.tile([0.4, 0.6], (len(X), 1))

            return BadForest()

    model = build_pipeline(PipelineSpec(ComponentSpec("bad")), estimators={"bad": Incomplete})
    fit = Trainer(example_request.trainer, diagnostics=frozenset({"feature_importance"})).fit_in_place(
        model,
        training,
    )
    assert fit["feature_importance"]["status"] == "warning"
    assert model.predict_proba(training.X).eq(0.6).all()


def test_train_rule_inputs_reach_only_selector(example_request, monkeypatch):
    from machine_learning_lib.data import load_dataset

    spec = replace(example_request.dataset, source="frame")
    frame = pd.read_parquet(spec.uri)
    frame["segment"] = ["target"] * 4 + ["other"] * 10
    filters = ("segment == 'target' and day < '2026-01-04'",)
    trainer = Trainer(replace(example_request.trainer, train_filters=filters))
    dataset = load_dataset(spec, frame=frame, train_filters=filters)
    train = dataset.training_data().train
    assert train.keys.tolist() == ["r01", "r02", "r03", "r04", "r05"]
    assert train.context.columns.tolist() == ["units", "day", "segment"]
    assert dataset.scoring_data("test").context.columns.tolist() == ["units"]
    assert dataset.scoring_data("validation").context.columns.tolist() == ["units"]
    model = build_pipeline(PipelineSpec(example_request.pipeline.estimator))
    fit = model.estimator.fit

    def check_rows(batch, *, context):
        assert batch.keys.tolist() == ["r01", "r02", "r03"]
        assert tuple(batch.X) == spec.features
        assert batch.context is None
        return fit(batch, context=context)

    monkeypatch.setattr(model.estimator, "fit", check_rows)
    trainer.fit_in_place(model, train)
    partial = frame.drop(columns="segment").iloc[-4:]
    scored = load_dataset(spec, frame=partial, score_only="test", train_filters=filters)
    pd.testing.assert_frame_equal(scored.scoring_data("test").X, dataset.scoring_data("test").X)
