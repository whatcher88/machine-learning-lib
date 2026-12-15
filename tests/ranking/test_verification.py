"""End-to-end execution plans, task outputs and frozen population checks."""

from copy import deepcopy
from dataclasses import asdict, replace

import pandas as pd
import pytest

from machine_learning_lib.backends.exchange import read_result, write_result
from machine_learning_lib.ranking import (
    exclusion,
    freeze,
    persist,
    reserve,
    resolve_logging,
    scoring_fingerprint,
    standings,
)
from machine_learning_lib.results import ResultStore
from machine_learning_lib.results._store import _insert_run, _prepare, _request
from machine_learning_lib.tasks import LocalTaskContext, run_task


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("task", [None, False, True])
@pytest.mark.parametrize("override", [None, False, True])
def test_flag_precedence(enabled, task, override):
    expected = next(flag for flag in (override, task, enabled) if flag is not None)
    assert resolve_logging("board", enabled=enabled, task=task, override=override) is expected


def test_no_implicit_competition():
    assert not resolve_logging(None)
    assert not resolve_logging(None, task=True, override=False)
    with pytest.raises(ValueError, match="name"):
        resolve_logging(None, override=True)
    with pytest.raises(ValueError, match="boolean"):
        resolve_logging("board", task="false")


def test_actual_tasks_share_identity_and_persist_verified_headlines(
    project,
    build,
    reference,
    monkeypatch,
    tmp_path,
):
    store = ResultStore(project.results_path, "example")
    evaluate = LocalTaskContext.evaluate
    observed = []

    def measure(ctx, batch, predictions, **kwargs):
        report = evaluate(ctx, batch, predictions, **kwargs)
        if batch.keys.tolist() == plan["partitions"]["partitions"]["test"]:
            observed.append(scoring_fingerprint(plan, batch))
        return report

    monkeypatch.setattr(LocalTaskContext, "evaluate", measure)
    for task in ("train", "cross_validation"):
        plan, request, dataset = build(task, request_id=task)
        assert reference.matches(plan)
        plan, request_hash = _request(request, plan)
        with store._connection(write=True) as db:
            run_id, acquired = reserve(db, reference, plan, agent=task, run_id=task)
            assert acquired
            _insert_run(db, run_id, request, plan, request_hash)
        observed.clear()
        actual = run_task(LocalTaskContext(project, request, dataset))
        assert observed == [reference.scoring] * actual.headline.fits
        assert actual.headline.comparability_key is None
        write_result(tmp_path, actual)
        result = read_result(tmp_path)
        with store._connection(write=True) as db:
            verified = persist(db, reference, plan, run_id, result, scoring_fingerprints=observed)
            tables, summary = _prepare(verified, None)
            store._commit(db, run_id, request, request_hash, plan, tables, summary, None, "local")
        restored = store.get_run(run_id)
        assert restored.headline == replace(
            actual.headline, comparability_key=reference.comparability_key
        )
        assert restored.metrics == actual.metrics
    with store._connection() as db:
        board = standings(db, "units", 1)
        assert [e["run_id"] for e in board.entries] == ["train", "cross_validation"]
        assert [e["rank"] for e in board.entries] == [1, 2]
        assert board.entries[1]["headline"] == asdict(restored.headline)
        assert board.entries[1]["metrics"] == restored.metrics
        assert [r["train_rows"] for r in board.entries] == [[5], [2, 5]]
        assert board.decisions == (("units_mae", "min"),)
        assert board.entries[1]["metrics"]["test/units_mae"] == pytest.approx(0.47913, abs=1e-5)
        controlled = standings(db, "units", 1, fold_plan=board.entries[1]["fold_plan"])
        assert [e["task"] for e in controlled.entries] == ["cross_validation"]


def test_planned_fingerprint_matches_actual_keys_context_labels_and_weights(build, reference):
    plan, _, dataset = build()
    batch = dataset.scoring_data("test")
    assert scoring_fingerprint(plan, batch) == reference.scoring
    changed = [
        replace(batch, y=1 - batch.y),
        replace(batch, sample_weight=batch.y + 1),
        replace(batch, context=batch.context.assign(units=batch.context.units + 1)),
        replace(
            batch, X=batch.X.iloc[::-1], y=batch.y.iloc[::-1], context=batch.context.iloc[::-1]
        ),
    ]
    for other in changed:
        assert scoring_fingerprint(plan, other) != reference.scoring


def test_allowed_differences_and_versioned_fixed_recipe(config, plan):
    config["vary"] += ["trainer.optimization", "trainer.loader", "trainer.max_epochs"]
    reference = freeze(config, plan)
    other = deepcopy(plan)
    other.update(model_name="trees", segments=["branch"], request_id="new")
    other["dataset"]["uri"] = "/a/mirror"
    other["trainer"].update(seed=17, learning_rate=0.5, batch_size=77, max_epochs=17)
    other["components"]["pipeline.estimator.name"]["path"] = "different"
    other["pipeline"]["estimator"] = {"name": "random_forest_classifier"}
    assert reference.matches(other)
    assert not reference.is_baseline(other)
    assert reference.comparability_key != freeze({**config, "version": 2}, plan).comparability_key
    for path, value in [
        ("snapshot", "another-pool"),
        ("package_digest", "new-evaluator"),
        ("dataset.features", ["visits"]),
        ("dataset.eval_filters", ["units > 0"]),
        ("pipeline.postprocessors", []),
        ("metric_definitions.units_mae.unit", "USD"),
        ("metric_definitions.units_mae.version", 2),
        ("metric_definitions.units_mae.direction", "max"),
        ("trainer.tie_break", ["cost"]),
        ("trainer.optimize", "cost"),
        ("fingerprints.scoring", "changed"),
        ("partitions.partitions.test", ["missing"]),
        ("options.score_on", "validation"),
    ]:
        changed = deepcopy(other)
        node = changed
        *parents, field = path.split(".")
        for parent in parents:
            node = node[parent]
        node[field] = value
        assert not reference.matches(changed), path


@pytest.mark.parametrize(
    "invalid",
    [
        {"version": True},
        {"reference": "wrong"},
        {"score_on": "validation"},
        {"vary": ["trainer.strategy"]},
        {"vary": ["dataset"]},
        {"vary": ["pipeline"]},
        {"budget": {"runs_per_agent": 0}},
        {"budget": {"seconds_per_run": -5}},
    ],
)
def test_invalid_reference_does_not_reserve(config, plan, invalid):
    with pytest.raises(ValueError):
        freeze({**config, **invalid}, plan)


def test_decision_definitions_must_be_complete(config, plan):
    plan["trainer"]["direction"] = "max"
    with pytest.raises(ValueError, match="direction"):
        freeze(config, plan)
    plan["trainer"].update(direction="min", tie_break=["other"])
    with pytest.raises(ValueError, match="other"):
        freeze(config, plan)


def test_changed_fold_inputs_or_incomplete_results_never_rank(project, build, reference):
    plan, request, dataset = build("cross_validation")
    result = run_task(LocalTaskContext(project, request, dataset))
    fingerprints = [reference.scoring] * 2

    def check(candidate, evidence=fingerprints):
        return exclusion(reference, plan, candidate, scoring_fingerprints=evidence)

    assert check(result) is None
    assert check(result, fingerprints[:1]) == "unverified"
    assert check(result, [reference.scoring, "different"]) == "incompatible"
    assert check(replace(result, metrics={"test/units_mae": 1.0})) == "disputed"
    assert check(replace(result, selected_point=None)) == "incomplete"
    assert check(replace(result, tables={})) == "incomplete"
    assert check(replace(result, headline=replace(result.headline, std=0))) == "incomplete"
    assert check(replace(result, headline=replace(result.headline, fits=1))) == "incomplete"
    folds = result.tables["folds"]
    for invalid in (
        folds.iloc[:1],
        pd.concat([folds, folds]),
        folds.assign(fold=[0, 0]),
        folds.assign(test_rows=1),
        folds.assign(point_id="different"),
        folds.drop(columns=["test/units_mae"]),
        folds.assign(**{"test/units_mae": [1, float("nan")]}),
        folds.assign(**{"validation/units_mae": [1, float("inf")]}),
        folds.assign(**{"test/units_mae": [1, 2]}),
    ):
        assert check(replace(result, tables={"folds": invalid})) == "incomplete"
    predictions = result.tables["predictions"]
    for invalid in (predictions.iloc[1:], predictions.iloc[::-1]):
        candidate = replace(result, tables={**result.tables, "predictions": invalid})
        assert check(candidate) == "incomplete"


def test_missing_tie_break_even_in_one_fold(project, build, config):
    base = project.templates / "base.yaml"
    base.write_text(
        base.read_text().replace("direction: min", "direction: min\n    tie_break: [roc_auc]")
        + "    - name: roc_auc\n"
    )
    reference = freeze(config, build()[0])
    plan, request, dataset = build("cross_validation")
    result = run_task(LocalTaskContext(project, request, dataset))
    fingerprints = [reference.scoring] * 2
    assert exclusion(reference, plan, result, scoring_fingerprints=fingerprints) is None
    for split in ("validation", "test"):
        metric = f"{split}/roc_auc"
        partial = replace(result, metrics={k: v for k, v in result.metrics.items() if k != metric})
        assert (
            exclusion(reference, plan, partial, scoring_fingerprints=fingerprints) == "incomplete"
        )
        folds = result.tables["folds"].copy()
        folds.at[1, metric] = float("nan")
        partial = replace(result, tables={"folds": folds})
        assert (
            exclusion(reference, plan, partial, scoring_fingerprints=fingerprints) == "incomplete"
        )


def test_cannot_freeze_a_synthetic_key_or_missing_population(config, plan):
    for value in (None, "", "units-v1"):
        plan["fingerprints"]["scoring"] = value
        with pytest.raises(ValueError, match="scoring evidence"):
            freeze(config, plan)
