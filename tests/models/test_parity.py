"""CPU contract shared by the native estimators, including an archive boundary."""

import json
from dataclasses import replace
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from machine_learning_lib import Batch
from machine_learning_lib.artifacts import ArchiveWriter, verify_archive
from machine_learning_lib.pipeline import archive_metadata, build_pipeline, load_pipeline
from machine_learning_lib.pipeline.estimators.catboost import CatBoostClassifier, CatBoostRegressor
from machine_learning_lib.pipeline.estimators.lightgbm import LightGBMClassifier, LightGBMRegressor
from machine_learning_lib.pipeline.estimators.sklearn import (
    RandomForestClassifier,
    RandomForestRegressor,
)
from machine_learning_lib.pipeline.estimators.xgboost import XGBoostClassifier, XGBoostRegressor
from machine_learning_lib.registry import Registry
from machine_learning_lib.training import Trainer
from machine_learning_lib.types import ComponentSpec, PipelineSpec, PreprocessorSpec, TrainerSpec

BOOSTERS = ("catboost", "lightgbm", "xgboost")
MODELS = {
    "catboost": (CatBoostClassifier, CatBoostRegressor),
    "lightgbm": (LightGBMClassifier, LightGBMRegressor),
    "xgboost": (XGBoostClassifier, XGBoostRegressor),
    "random_forest": (RandomForestClassifier, RandomForestRegressor),
}
CLASSES = {"binary": ("accept", "reject"), "multiclass": ("zinc", "amber", "blue")}
POLICY = TrainerSpec(seed=17, optimize="loss", direction="min")
DIAGNOSTICS = frozenset({"training_history", "feature_importance"})


def sample(problem, start=0, count=144):
    i = np.arange(start, start + count)
    keys = pd.MultiIndex.from_arrays([i % 4, i], names=["store", "row"])
    frame = pd.DataFrame(
        {
            "region": pd.Categorical(
                np.array(["west", "east", None, "east"])[i % 4],
                categories=["east", "unused", "west"],
            ),
            "price": (i % 3 - 1) * 4.0 + (i % 7) / 10,
            "stock": (i % 2 == 0),
            "brand": np.array(["A", "B", "C", None, "D"])[i % 5],
        },
        index=keys,
    )
    if problem == "regression":
        y = frame.price * 1.5 - 0.75
    else:
        labels = np.array(CLASSES[problem])
        y = pd.Series(labels[np.minimum(i % 3, len(labels) - 1)], index=keys)
    return Batch(frame, y, sample_weight=pd.Series(1.0 + (i % 7), index=keys))


def recipe(name, problem):
    groups = (PreprocessorSpec(("price",), (ComponentSpec("standard_scaler"),)),)
    if name == "random_forest":
        groups += (PreprocessorSpec(("region", "brand"), (ComponentSpec("one_hot_encoder"),)),)
        parameters = {"n_estimators": 40, "max_depth": 6}
    else:
        parameters = {"iterations": 12, "depth": 3, "learning_rate": 0.25}
    return PipelineSpec(
        ComponentSpec(name, parameters),
        preprocessors=groups,
        classes=CLASSES.get(problem, ()),
        positive_class="accept" if problem == "binary" else None,
        units="items" if problem == "regression" else None,
        scale="standardized" if problem == "regression" else "original",
    )


def restore(model):
    writer = ArchiveWriter()
    model.save(writer)
    lock = {
        "python": "3.11",
        "platform": "test",
        "packages": {"machine-learning-lib": {"version": "1", "sha256": "a" * 64}},
    }
    data = writer.finish(
        components_package=None,
        wheel=None,
        environment_lock=json.dumps(lock).encode(),
        **archive_metadata(model),
    )
    return load_pipeline(verify_archive(data, trusted_sha256=sha256(data).hexdigest()))


@pytest.mark.parametrize("name", MODELS)
def test_variant_contracts_without_optional_imports(name):
    catalog = Registry()
    entries = {e.name: e for e in catalog.components("estimator")}
    classifier, regressor = MODELS[name]
    assert entries[f"{name}_classifier"].symbol is classifier
    assert entries[f"{name}_regressor"].symbol is regressor
    assert classifier.capabilities.problems == {"binary", "multiclass"}
    assert classifier.capabilities.prediction_fields == {"probability", "probabilities"}
    assert regressor.capabilities.problems == {"regression"}
    assert regressor.capabilities.prediction_fields == {"value"}
    for problem in ("binary", "multiclass", "regression"):
        expected = regressor if problem == "regression" else classifier
        assert entries[catalog.estimator_name(name, problem)].symbol is expected


def check_native_objective(model, name, problem):
    native = model.estimator._model
    if name == "catboost":
        losses = {"binary": "Logloss", "multiclass": "MultiClass", "regression": "RMSE"}
        assert native.get_param("loss_function") == losses[problem]
    elif name == "lightgbm":
        assert native.params["objective"] == problem
    elif name == "xgboost":
        losses = {
            "binary": "binary:logistic",
            "multiclass": "multi:softprob",
            "regression": "reg:squarederror",
        }
        assert json.loads(native.save_config())["learner"]["objective"]["name"] == losses[problem]
    else:
        from sklearn import ensemble

        assert type(native) is getattr(ensemble, type(model.estimator).__name__)


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("problem", ["binary", "multiclass", "regression"])
def test_cpu_round_trip(name, problem):
    if name in BOOSTERS:
        pytest.importorskip(name)
    spec = recipe(name, problem)
    model = build_pipeline(spec, problem=problem)
    variant = "regressor" if problem == "regression" else "classifier"
    explicit = replace(spec, estimator=replace(spec.estimator, name=f"{name}_{variant}"))
    assert type(build_pipeline(explicit, problem=problem).estimator) is type(model.estimator)
    train = sample(problem)
    stopping = sample(problem, 200, 36) if name in BOOSTERS else None
    fit = Trainer(POLICY, diagnostics=DIAGNOSTICS).fit_in_place(model, train, stopping=stopping)
    check_native_objective(model, name, problem)
    assert model.input_schema.vocabularies["region"] == ("east", "west")
    X = sample(problem, 301, 9).X.iloc[::-1].copy()
    X["brand"] = "unseen"
    X["region"] = pd.Categorical(["other"] * len(X))
    prediction = model.predict(X)
    assert prediction.keys.equals(X.index)
    assert model.output_schema.classes == spec.classes
    assert model.output_schema.positive_class == spec.positive_class
    assert model.output_schema.units == spec.units
    assert model.output_schema.scale == spec.scale
    if problem == "binary":
        assert model.output_schema.fields == ("probability",)
        assert (prediction.probability > 0.5).equals(X.price < 0)
    elif problem == "multiclass":
        assert model.output_schema.fields == ("probabilities",)
        assert tuple(prediction.probabilities) == CLASSES[problem]
        assert prediction.probabilities.idxmax(axis=1).tolist() == [
            CLASSES[problem][i % 3] for i in X.index.get_level_values("row")
        ]
    else:
        assert model.output_schema.fields == ("value",)
        assert prediction.value.corr(X.price) > 0.95

    history = fit["training_history"]
    if name == "random_forest":
        assert history["status"] == "unavailable"
    else:
        assert set(history.split) == {"train", "stopping"}
        assert history.metric.notna().all() and np.isfinite(history.value).all()
        for _, group in history.groupby(["split", "metric"]):
            assert group.step.tolist() == list(range(1, len(group) + 1))
    importance = fit["feature_importance"]
    assert importance.feature.tolist() == list(model.input_schema.generated_names)
    assert importance.source_feature.tolist() == [
        model.input_schema.source_columns[k] for k in importance.feature
    ]
    assert importance.loc[importance.value.idxmax(), "source_feature"] == "price"
    assert np.isfinite(importance.value).all()
    assert importance.method.nunique() == importance.scale.nunique() == 1

    restored = restore(model)
    assert restored.schema == model.schema
    replay = restored.predict(X)
    pd.testing.assert_frame_equal(prediction.fields, replay.fields, check_exact=True)
    if prediction.probabilities is not None:
        pd.testing.assert_frame_equal(
            prediction.probabilities, replay.probabilities, check_exact=True
        )
    reordered = restored.predict(X[X.columns[::-1]])
    pd.testing.assert_frame_equal(reordered.fields, replay.fields, check_exact=True)
    with pytest.raises(ValueError, match="Missing features"):
        restored.predict(X.iloc[:, 1:])


@pytest.mark.parametrize("name", MODELS)
def test_weighted_binary_and_unknown_categories(name):
    if name in BOOSTERS:
        pytest.importorskip(name)
    train = sample("binary")
    flipped = train.y.copy()
    flipped.iloc[::6] = "reject"
    weights = pd.Series(1.0, index=train.keys)
    weights.iloc[::6] = 100.0
    X = train.X.iloc[:12].copy()
    X["brand"] = "unknown"
    probabilities = []
    for w in (None, weights):
        model = build_pipeline(recipe(name, "binary"), problem="binary")
        Trainer(POLICY).fit_in_place(model, replace(train, y=flipped, sample_weight=w))
        probabilities.append(model.predict_proba(X))
        if name in BOOSTERS:
            missing = X.assign(brand=pd.Series(None, index=X.index, dtype="string"))
            pd.testing.assert_series_equal(model.predict_proba(missing), probabilities[-1])
    assert not np.allclose(*probabilities)


def test_catboost_matches_weighted_native_model(tmp_path, monkeypatch):
    catboost = pytest.importorskip("catboost")
    monkeypatch.chdir(tmp_path)
    train = sample("binary")
    spec = recipe("catboost", "binary")
    model = build_pipeline(spec, problem="binary")
    Trainer(POLICY).fit_in_place(model, train)
    transformed = model.transform(train.X)
    transformed["brand"] = transformed.brand.cat.codes
    transformed["region"] = transformed.region.cat.codes
    transformed["stock"] = transformed.stock.astype(float)
    reference = catboost.CatBoostClassifier(
        **spec.estimator.parameters,
        thread_count=1,
        verbose=False,
        random_seed=POLICY.seed,
        allow_writing_files=False,
    )
    reference.fit(
        transformed,
        train.y.eq("reject").astype(int).to_numpy(),
        cat_features=["region", "brand"],
        sample_weight=train.sample_weight.to_numpy(),
    )
    assert model.estimator._model.get_cat_feature_indices() == [1, 3]
    np.testing.assert_allclose(
        model.predict_proba(train.X),
        reference.predict_proba(transformed)[:, 0],
        rtol=1e-12,
        atol=1e-12,
    )
    assert not (tmp_path / "catboost_info").exists()


@pytest.mark.parametrize("name", BOOSTERS)
def test_inner_stopping_retains_best_iteration(name):
    pytest.importorskip(name)
    train = sample("binary")
    stopping = sample("binary", 200, 36)
    stopping = replace(stopping, y=stopping.y.map({"accept": "reject", "reject": "accept"}))
    spec = recipe(name, "binary")
    model = build_pipeline(spec, problem="binary")
    Trainer(replace(POLICY, patience=2)).fit_in_place(model, train, stopping=stopping)
    history = model.estimator.training_history()
    assert history[history.split == "stopping"].step.tolist() == [1, 2, 3]
    one = replace(
        spec, estimator=ComponentSpec(name, {**spec.estimator.parameters, "iterations": 1})
    )
    best = build_pipeline(one, problem="binary")
    Trainer(POLICY).fit_in_place(best, train)
    np.testing.assert_allclose(model.predict_proba(train.X), best.predict_proba(train.X))


@pytest.mark.parametrize("name", BOOSTERS)
@pytest.mark.parametrize(
    "problem,metric,native_metrics",
    [
        ("binary", "auc", ("AUC:use_weights=true", "auc", "auc")),
        ("binary", "log_loss", ("Logloss", "binary_logloss", "logloss")),
        ("multiclass", "log_loss", ("MultiClass", "multi_logloss", "mlogloss")),
        ("regression", "rmse", ("RMSE", "rmse", "rmse")),
        ("regression", "mae", ("MAE", "l1", "mae")),
    ],
)
def test_explicit_variant_stops_on_weighted_metric(name, problem, metric, native_metrics):
    pytest.importorskip(name)
    spec = recipe(name, problem)
    variant = "regressor" if problem == "regression" else "classifier"
    params = {**spec.estimator.parameters, "eval_metric": metric, "depth": 1}
    spec = replace(spec, estimator=ComponentSpec(f"{name}_{variant}", params))
    model = build_pipeline(spec, problem=problem)
    train = sample(problem)
    stopping = sample(problem, 200, 48)
    if metric == "auc":
        # Only the validation split is weighted. The flipped rows change its AUC.
        train = replace(train, sample_weight=None)
        flipped = stopping.y.iloc[::4].map({"accept": "reject", "reject": "accept"})
        stopping.y.iloc[::4] = flipped
        stopping.sample_weight.iloc[::4] = 11.0
    Trainer(replace(POLICY, patience=2)).fit_in_place(model, train, stopping=stopping)
    check_native_objective(model, name, problem)
    restored = restore(model)
    assert restored.estimator.eval_metric == metric
    history = restored.estimator.training_history()
    native = native_metrics[BOOSTERS.index(name)]
    scores = history.loc[(history.split == "stopping") & (history.metric == native), "value"]
    prediction = restored.predict(stopping.X)
    weights = stopping.sample_weight
    if metric == "auc":
        from sklearn.metrics import roc_auc_score

        expected = roc_auc_score(
            stopping.y.eq("accept"), prediction.probability, sample_weight=weights
        )
        assert scores.max() == pytest.approx(expected)
        return
    if problem == "binary":
        probs = prediction.probability
        errors = -np.log(np.where(stopping.y.eq("accept"), probs, 1 - probs))
    elif problem == "multiclass":
        probs = prediction.probabilities
        actual = probs.columns.get_indexer(stopping.y)
        errors = -np.log(probs.to_numpy()[np.arange(len(actual)), actual])
    else:
        errors = (prediction.value - stopping.y).abs()
        if metric == "rmse":
            errors = errors**2
    expected = np.average(errors, weights=weights)
    if metric == "rmse":
        expected = np.sqrt(expected)
    assert scores.min() == pytest.approx(expected, abs=2e-6)


@pytest.mark.parametrize("name", BOOSTERS)
def test_eval_metric_is_problem_specific(name):
    classifier, regressor = MODELS[name]
    with pytest.raises(ValueError, match="eval_metric"):
        classifier(eval_metric="rmse")
    with pytest.raises(ValueError, match="eval_metric"):
        classifier.validate_parameters("multiclass", {"eval_metric": "auc"})
    with pytest.raises(ValueError, match="eval_metric"):
        regressor.validate_parameters("regression", {"eval_metric": "log_loss"})


@pytest.mark.parametrize("name", BOOSTERS)
def test_auc_requires_positive_weight_for_both_classes(name):
    pytest.importorskip(name)
    spec = replace(recipe(name, "binary"), estimator=ComponentSpec(name, {"eval_metric": "auc"}))
    model = build_pipeline(spec, problem="binary")
    stopping = sample("binary", 200, 48)
    stopping.sample_weight.loc[stopping.y.eq("accept")] = 0.0
    with pytest.raises(ValueError, match="both classes"):
        Trainer(POLICY).fit_in_place(model, sample("binary"), stopping=stopping)


@pytest.mark.parametrize("name", BOOSTERS)
def test_undeclared_stopping_class_and_inconsistent_saved_layout(name, memory_files):
    pytest.importorskip(name)
    spec = recipe(name, "binary")
    train = sample("binary")
    stopping = sample("binary", start=200, count=6)
    invalid = replace(stopping, y=pd.Series("unknown", index=stopping.keys))
    with pytest.raises(ValueError, match="Unknown class"):
        Trainer(POLICY).fit_in_place(build_pipeline(spec, problem="binary"), train, stopping=invalid)
    model = build_pipeline(spec, problem="binary")
    Trainer(POLICY).fit_in_place(model, train)
    model.save(memory_files)
    _, regressor = MODELS[name]
    with pytest.raises(ValueError, match="problem"):
        regressor.load(memory_files)
    state = json.loads(memory_files.read_bytes("estimator.json"))
    state["layout"]["schema"]["vocabularies"]["region"].reverse()
    memory_files.write_bytes("estimator.json", json.dumps(state).encode())
    with pytest.raises(ValueError, match="schema"):
        load_pipeline(memory_files)


@pytest.mark.parametrize(
    ("parameters", "objective", "metric"),
    [
        ({"eval_metric": "mae"}, "RMSE", "MAE"),
        ({"loss_function": "mae", "eval_metric": "rmse"}, "MAE", "RMSE"),
        ({"loss_function": "MAE"}, "MAE", "MAE"),
    ],
)
def test_catboost_regression_loss_round_trip(parameters, objective, metric):
    pytest.importorskip("catboost")
    spec = recipe("catboost", "regression")
    estimator = replace(spec.estimator, parameters={**spec.estimator.parameters, **parameters})
    model = build_pipeline(replace(spec, estimator=estimator), problem="regression")
    Trainer(POLICY, diagnostics=DIAGNOSTICS).fit_in_place(
        model, sample("regression"), stopping=sample("regression", 200, 36)
    )
    restored = restore(model)
    for adapter in (model.estimator, restored.estimator):
        assert adapter.loss_function == objective.lower()
        native = adapter._model.get_all_params()
        assert native["loss_function"] == objective
        assert native["eval_metric"] == metric
    rows = sample("regression", 301, 9).X
    pd.testing.assert_frame_equal(
        model.predict(rows).fields, restored.predict(rows).fields, check_exact=True
    )


def test_catboost_regression_rejects_unknown_loss():
    with pytest.raises(ValueError, match="loss_function"):
        CatBoostRegressor(loss_function="log_loss")


def test_prior_catboost_regressor_state_defaults_to_rmse(memory_files):
    pytest.importorskip("catboost")
    model = build_pipeline(recipe("catboost", "regression"), problem="regression")
    Trainer(POLICY).fit_in_place(model, sample("regression"))
    model.save(memory_files)
    state = json.loads(memory_files.read_bytes("estimator.json"))
    del state["parameters"]["loss_function"]
    memory_files.write_bytes("estimator.json", json.dumps(state).encode())
    restored = load_pipeline(memory_files)
    assert restored.estimator.loss_function == "rmse"
    assert restored.estimator._model.get_all_params()["loss_function"] == "RMSE"
