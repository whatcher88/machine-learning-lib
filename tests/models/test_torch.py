"""CPU network fitting, logits, embeddings and checkpoint reconstruction."""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from machine_learning_lib.pipeline import build_pipeline, load_pipeline
from machine_learning_lib.registry import Registry
from machine_learning_lib.training import Trainer
from machine_learning_lib.types import ComponentSpec, PipelineSpec

from test_parity import CLASSES, DIAGNOSTICS, POLICY, recipe, restore, sample

TRAINING = replace(POLICY, max_epochs=8, learning_rate=0.025, batch_size=23, patience=2)


@pytest.fixture(autouse=True)
def torch():
    return pytest.importorskip("torch")


def mlp(problem):
    component = ComponentSpec(
        "tabular_mlp", {"hidden": [16, 8], "dropout": 0.15, "embedding_dim": 3}
    )
    spec = replace(recipe("tabular_mlp", problem), estimator=component)
    return build_pipeline(spec, problem=problem)


@pytest.mark.parametrize("problem", ["binary", "multiclass", "regression"])
def test_mixed_mlp_checkpoint(problem, torch):
    train = sample(problem)
    model = mlp(problem)
    rng = torch.get_rng_state()
    threads = torch.get_num_threads()
    fit = Trainer(TRAINING, diagnostics=DIAGNOSTICS).fit(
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


def test_weighted_checkpoint_restores_minimum_held_out_loss():
    model = mlp("binary")
    stopping = sample("binary", 500, 32)
    stopping = replace(stopping, y=stopping.y.map({"accept": "reject", "reject": "accept"}))
    Trainer(TRAINING).fit(model, sample("binary"), stopping=stopping)
    history = model.estimator.training_history()
    losses = history.loc[history.split == "stopping", "value"]
    assert len(losses) < TRAINING.max_epochs
    probability = model.predict_proba(stopping.X)
    actual = stopping.y.eq("accept")
    loss = -np.log(np.where(actual, probability, 1 - probability))
    assert np.average(loss, weights=stopping.sample_weight) == pytest.approx(losses.min(), rel=1e-5)


@pytest.mark.parametrize("name", ["sales_net", "probability_net"])
def test_project_network_link_once_and_reload(name, monkeypatch, memory_files, torch):
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    registry = Registry("network_ml")
    spec = PipelineSpec(ComponentSpec(name, {"width": 5}), positive_class="reject")
    model = build_pipeline(spec, registry=registry)
    train = sample("binary")
    train = replace(train, X=train.X[["price"]])
    Trainer(TRAINING).fit(model, train)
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
            Trainer(replace(TRAINING, loss="bce_with_logits")).fit(
                build_pipeline(spec, registry=registry), train
            )


def test_device_and_checkpoint_metadata(monkeypatch, memory_files, torch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    train = sample("binary")
    with pytest.raises(ValueError, match="cuda"):
        Trainer(replace(TRAINING, device="cuda")).fit(mlp("binary"), train)
    model = mlp("binary")
    Trainer(TRAINING).fit(model, train)
    model.save(memory_files)
    state = json.loads(memory_files.read_bytes("estimator.json"))
    state["factory_version"] += 1
    memory_files.write_bytes("estimator.json", json.dumps(state).encode())
    with pytest.raises(ValueError, match="version"):
        load_pipeline(memory_files)


def test_new_process_restores_cpu_checkpoint(tmp_path, memory_files):
    model = mlp("binary")
    train = sample("binary")
    Trainer(TRAINING).fit(model, train)
    model.save(memory_files)
    for name, data in memory_files.members.items():
        path = tmp_path / name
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
