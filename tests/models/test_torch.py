"""CPU network fitting, logits, embeddings and checkpoint reconstruction."""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_parity import CLASSES, DIAGNOSTICS, POLICY, recipe, restore, sample

from machine_learning_lib.pipeline import build_pipeline, load_pipeline
from machine_learning_lib.registry import Registry
from machine_learning_lib.training import Trainer
from machine_learning_lib.types import ComponentSpec, PipelineSpec

TRAINING = replace(POLICY, max_epochs=8, learning_rate=0.025, batch_size=23, patience=2)
NETWORKS = {
    "tabular_mlp": {"hidden": [16, 8], "dropout": 0.15, "embedding_dim": 3},
    "ft_transformer": {"embedding_dim": 8, "num_heads": 2, "depth": 1, "hidden": [8]},
}


@pytest.fixture(autouse=True)
def torch():
    return pytest.importorskip("torch")


def network(name, problem):
    component = ComponentSpec(name, NETWORKS[name])
    spec = replace(recipe(name, problem), estimator=component)
    return build_pipeline(spec, problem=problem)


@pytest.mark.parametrize("name", NETWORKS)
@pytest.mark.parametrize("problem", ["binary", "multiclass", "regression"])
def test_mixed_network_checkpoint(name, problem, torch):
    train = sample(problem)
    model = network(name, problem)
    rng = torch.get_rng_state()
    threads = torch.get_num_threads()
    fit = Trainer(TRAINING, diagnostics=DIAGNOSTICS).fit_in_place(
        model, train, stopping=sample(problem, 500, 18)
    )
    assert torch.equal(torch.get_rng_state(), rng)
    assert torch.get_num_threads() == threads
    assert fit["feature_importance"]["status"] == "unavailable"
    history = fit["training_history"]
    assert set(history.split) == {"train", "stopping"}
    assert np.isfinite(history.value).all()
    X = train.X.iloc[[1]].assign(brand="unseen")
    X["region"] = pd.Categorical([None], categories=["north", "south"])
    prediction = model.predict(X)
    assert prediction.keys.equals(X.index)
    assert model.output_schema.classes == CLASSES.get(problem, ())
    assert model.output_schema.units == model.spec.units
    assert model.output_schema.scale == model.spec.scale
    # Recreate this single forward pass from the expected tensor order and token IDs.
    numeric = torch.tensor([[model.transform(X).price.item(), 0.0]], dtype=torch.float32)
    with torch.inference_mode():
        raw = model.estimator._model(numeric, torch.tensor([[0, 1]]))
    if problem == "binary":
        assert prediction.probability.item() == pytest.approx(1 - raw.sigmoid().item())
    elif problem == "multiclass":
        assert tuple(prediction.probabilities) == CLASSES[problem]
        np.testing.assert_allclose(prediction.probabilities, raw.softmax(1).numpy())
    else:
        assert prediction.value.item() == pytest.approx(raw.item())
    replay = restore(model).predict(X)
    pd.testing.assert_frame_equal(prediction.fields, replay.fields, check_exact=True)
    if prediction.probabilities is not None:
        pd.testing.assert_frame_equal(
            prediction.probabilities, replay.probabilities, check_exact=True
        )


@pytest.mark.parametrize("name", NETWORKS)
def test_weighted_checkpoint_restores_minimum_held_out_loss(name):
    model = network(name, "binary")
    stopping = sample("binary", 500, 32)
    stopping = replace(stopping, y=stopping.y.map({"accept": "reject", "reject": "accept"}))
    Trainer(TRAINING).fit_in_place(model, sample("binary"), stopping=stopping)
    history = model.estimator.training_history()
    losses = history.loc[history.split == "stopping", "value"]
    assert len(losses) < TRAINING.max_epochs
    probability = model.predict_proba(stopping.X)
    actual = stopping.y.eq("accept")
    loss = -np.log(np.where(actual, probability, 1 - probability))
    assert np.average(loss, weights=stopping.sample_weight) == pytest.approx(losses.min(), rel=1e-5)


@pytest.mark.parametrize("name", NETWORKS)
def test_zero_weight_targets_do_not_change_training(name):
    train = sample("regression", count=16)
    train.sample_weight.iloc[::2] = 0
    altered = train.y.copy()
    altered.iloc[::2] = 1000
    predictions = []
    for target in (train.y, altered):
        model = network(name, "regression")
        Trainer(replace(TRAINING, max_epochs=1)).fit_in_place(model, replace(train, y=target))
        predictions.append(model.predict(train.X).value)
    pd.testing.assert_series_equal(*predictions, check_exact=True)


@pytest.mark.parametrize("name", NETWORKS)
@pytest.mark.parametrize("column", ["price", "brand"])
def test_single_row_single_feature_residual_fit(name, column):
    train = sample("regression", count=1)
    train = replace(train, X=train.X[[column]])
    params = {"hidden": [8, 8], "activation": "mish", "residual": True}
    model = build_pipeline(PipelineSpec(ComponentSpec(name, params)), problem="regression")
    Trainer(replace(TRAINING, max_epochs=1)).fit_in_place(model, train)
    X = sample("regression", start=1, count=4).X[[column]]
    values = model.predict(X).value
    assert np.isfinite(values).all()
    pd.testing.assert_series_equal(values, restore(model).predict(X).value, check_exact=True)


@pytest.mark.parametrize("name", ["sales_net", "probability_net"])
def test_project_network_link_once_and_reload(name, monkeypatch, memory_files, torch):
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    registry = Registry("network_ml")
    spec = PipelineSpec(ComponentSpec(name, {"width": 5}), positive_class="reject")
    model = build_pipeline(spec, registry=registry)
    train = sample("binary")
    train = replace(train, X=train.X[["price"]])
    Trainer(TRAINING).fit_in_place(model, train)
    with torch.inference_mode():
        values = model.estimator._model(torch.tensor(train.X.values, dtype=torch.float32))
        if name == "sales_net":
            values = values.sigmoid()
    np.testing.assert_allclose(model.predict_proba(train.X), values.flatten().numpy(), atol=1e-7)
    model.save(memory_files)
    restored = load_pipeline(memory_files, registry=Registry("network_ml"))
    assert restored.estimator.width == 5
    pd.testing.assert_series_equal(
        model.predict_proba(train.X), restored.predict_proba(train.X), check_exact=True
    )
    if name == "probability_net":
        with pytest.raises(ValueError, match="loss"):
            Trainer(replace(TRAINING, loss="bce_with_logits")).fit_in_place(
                build_pipeline(spec, registry=registry), train
            )


def test_device_and_checkpoint_metadata(monkeypatch, memory_files, torch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    train = sample("binary")
    with pytest.raises(ValueError, match="cuda"):
        Trainer(replace(TRAINING, device="cuda")).fit_in_place(network("tabular_mlp", "binary"), train)
    model = network("tabular_mlp", "binary")
    Trainer(TRAINING).fit_in_place(model, train)
    model.save(memory_files)
    state = json.loads(memory_files.read_bytes("estimator.json"))
    state["factory_version"] += 1
    memory_files.write_bytes("estimator.json", json.dumps(state).encode())
    with pytest.raises(ValueError, match="version"):
        load_pipeline(memory_files)


def test_version_one_mlp_checkpoint_and_initialization(memory_files, torch):
    """A v1 factory created embedding tables first, then a flat stack of dense layers."""
    model = network("tabular_mlp", "binary")
    train = sample("binary")
    Trainer(replace(TRAINING, max_epochs=1)).fit_in_place(model, train)
    model.save(memory_files)
    state = json.loads(memory_files.read_bytes("estimator.json"))
    assert state["factory_version"] == 1
    state["parameters"].pop("residual")
    memory_files.write_bytes("estimator.json", json.dumps(state).encode())

    nn = torch.nn
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(TRAINING.seed)
        legacy = nn.Module()
        legacy.embeddings = nn.ModuleList([nn.Embedding(4, 3), nn.Embedding(6, 3)])
        legacy.layers = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(8, 1),
        )
        torch.random.default_generator.manual_seed(TRAINING.seed)
        current = model.estimator.build_network(model.input_schema)
    torch.testing.assert_close(legacy.state_dict(), current.state_dict(), rtol=0, atol=0)
    restored = load_pipeline(memory_files)
    pd.testing.assert_series_equal(
        restored.predict_proba(train.X), model.predict_proba(train.X), check_exact=True
    )


@pytest.mark.parametrize("name", NETWORKS)
def test_new_process_restores_cpu_checkpoint(name, tmp_path, memory_files):
    model = network(name, "binary")
    train = sample("binary")
    Trainer(TRAINING).fit_in_place(model, train)
    model.save(memory_files)
    for member, data in memory_files.members.items():
        path = tmp_path / member
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    X = train.X.iloc[:1].assign(brand="new")
    X.to_parquet(tmp_path / "batch.parquet")
    code = """
from pathlib import Path
import pandas as pd
from machine_learning_lib.pipeline import load_pipeline

class Reader:
    def read_bytes(self, name):
        return Path(name).read_bytes()

model = load_pipeline(Reader())
print(model.predict_proba(pd.read_parquet("batch.parquet")).item())
"""
    completed = subprocess.run(
        [sys.executable, "-I", "-W", "error", "-c", code],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert float(completed.stdout) == model.predict_proba(X).item()
