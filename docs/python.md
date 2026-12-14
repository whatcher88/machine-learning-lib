# One visits model through YAML and Python

For agent experiments, use the project recipe and the JSON CLI. The project owns the snapshot, split rules, effective configuration, run ID, result tables and verified model. A project author implements a [custom component](components.md#project-registry) in Python once and exports it from its category. Agents can then select that component and change its parameters in YAML.

Developers can also use the same pipeline, trainer and scorer directly with keyed pandas data. This path creates no project, task, worker or result database. The [CatBoost notebook](../examples/train_catboost.ipynb) constructs the synthetic data from scratch. The [comparison notebook](../examples/compare_models.ipynb) fits CatBoost and a random forest in a manual loop.

## Run a managed experiment

From the checkout root, use the [quickstart environment](../README.md#try-the-local-fixture) and install the two model extras for this example. Copy the [fixture](../tests/fixtures/visits) so that the source snapshot and template stay unchanged.

```sh
python -m pip install --no-build-isolation '.[catboost,lightgbm]'
export ML_PROJECT="$(mktemp -d)/visits"
cp -R tests/fixtures/visits "$ML_PROJECT"
ml components --kind estimator --json
ml components --kind metric --json
ml validate visits --show-resolved --request-id visits-cat --json
ml run visits --request-id visits-cat --json
```

Read the returned `run_id` and substitute it for `RUN_ID`. Check the resolved class, partitions, fingerprints and metric names. The validation table contains 400 session IDs, the raw probability, the calibrated probability and the label.

```sh
ml inspect RUN_ID --json
ml table RUN_ID predictions --json
ml table RUN_ID segments --dimension channel --json
```

To try another model, edit `pipeline.estimator.name` in `$ML_PROJECT/templates/visits.yaml` from `catboost_classifier` to `lightgbm_classifier`. Both accept the parameters in [this recipe](../tests/fixtures/visits/templates/visits.yaml). Validate the change and use a fresh request ID. The last command replays the first run's saved scoring plan even after the edit.

```sh
ml validate visits --show-resolved --request-id visits-light --json
ml run visits --request-id visits-light --json
ml run visits --task evaluate --source-run-id RUN_ID --json
```

## Fit the same CatBoost model directly

This example reads the fixture's Parquet file from the checkout root. Only the data file and the CatBoost extra are needed. Each of 17 days has 200 sessions with immediate outcomes. Keep the original session IDs on every batch.

| IDs | Purpose | Managed setting |
|---|---|---|
| 0–1799 | Learn preprocessing, then sample estimator rows | Remaining training rows |
| 1800–2199 | Select the stopping checkpoint | `inner_validation_days: 2` |
| 2200–2599 | Fit Platt calibration | `calibration.window_days: 2` |
| 2600–2999 | Evaluate once | `score_on: validation` |
| 3000–3399 | Reserved test population | `test_period` |

```python
import pandas as pd
import machine_learning_lib as ml
from machine_learning_lib.evaluation.metrics import binary_log_loss, brier_score, roc_auc

rows = pd.read_parquet("tests/fixtures/visits/visits.parquet").set_index("id")

def batch(start, stop):
    frame = rows.iloc[start:stop]
    return ml.Batch(frame[["visits", "channel"]], frame.converted)

train, stopping = batch(0, 1800), batch(1800, 2200)
calibration, validation = batch(2200, 2600), batch(2600, 3000)

pipeline = ml.BinaryPipeline(
    preprocessors=[
        ml.ColumnGroup(["visits"], [ml.Imputer(strategy="median")]),
        ml.ColumnGroup(["channel"], [
            ml.ConstantImputer(value="unknown"),
            ml.RareCategories(min_count=6),
        ]),
    ],
    estimator=ml.CatBoostClassifier(
        iterations=150, depth=4, learning_rate=0.08, eval_metric="log_loss"
    ),
    calibrator=ml.Platt(),
    postprocessors=[ml.Threshold(cutoff=0.30)],
)
trainer = ml.Trainer(
    seed=42, patience=12, sampler=ml.RandomUnderSampler(minority_to_majority=0.5)
)
result = trainer.fit(pipeline, train=train, stopping=stopping, calibration=calibration)
predictions = result.pipeline.predict(validation.X)
evaluator = ml.PipelineEvaluator(
    metrics=[binary_log_loss, roc_auc, brier_score], segments=["channel"]
)
report = evaluator.evaluate(result.pipeline, validation)
print(result.sampling, result.best_iteration, result.duration_seconds)
print(result.history, result.feature_importance)
print(report.metrics, report.segments)
pd.testing.assert_frame_equal(report.predictions.fields, predictions.fields, check_exact=True)
```

On this fixture the sampler keeps 642 negatives and all 321 positives. The managed score `validation/binary_log_loss` and the direct score `report.metrics["binary_log_loss"]` are both about 0.461475 on the pinned CPU environment. The [parity tests](../tests/api/test_native_parity.py) compare the keyed outputs and scores after reload. They also exercise a core-only logistic regression variant.

## Fit and evaluation contracts

- `Batch(X, y, sample_weight=..., context=..., inference_context=...)` requires the same keys in the same order. Use stable unique indices across disjoint fit, stopping, calibration and optional `correction=` batches. Direct callers choose the holdouts and ensure outcome maturity. The managed planner uses the recipe to enforce time boundaries and label horizons. Keep evaluation rows separate in both cases.
- Direct `Trainer(...).fit` fits a private copy of the unfitted pipeline. Reuse the recipe, trainer and evaluator across candidates. Every stage occurrence and sampler must support deep copying. Histories and native importance are requested by default. An unsupported table returns `None` on the result and a reason in `result.diagnostics`. Selected iterations and epochs are one-based. Models without a selected checkpoint return `None`. The duration covers the fit and requested diagnostics.
- `Trainer(resolved_trainer_spec)` retains the existing in-place protocol for tasks and project subclasses. The returned `FitResult` implements the diagnostics dictionary interface. Pass one source of fit settings per trainer. Configured project trainers remain selected by `trainer.name`.
- `BinaryPipeline` accepts `classes` and `positive_class`. `Threshold` uses the fitted positive label at or above the cutoff. `MulticlassPipeline(classes=[...], estimator=...)` preserves the requested column order in `predictions.probabilities`. `RegressionPipeline(units="items", estimator=...)` exposes `predictions.value`. Use [column groups](models.md#prepare-mixed-features) for all three. Encode categories for scikit-learn and keep strings for native categorical adapters.
- `PipelineEvaluator` predicts once per call. Segments use those same predictions. Supply a column list or a map such as `{"Visits": {"low": "visits < 3", "high": "visits >= 3"}}`. The result exposes `metrics`, `segments`, `predictions`, `tables`, `counts` and `undefined`. Inspect status and reason for a sparse slice. Scoring weights come from the evaluation batch. `threshold=` on `evaluate` replays an operating point for `recall_at_1pct_fpr`. It leaves the pipeline's decision cutoff unchanged.
- For grouped calibration or a context-dependent step, declare `inference_context=["region"]` on the pipeline and provide those columns in `Batch.inference_context` or `predict(X, context=...)`. Keep observed outcomes in the target or evaluation context. A learned postprocessor such as `UnitBias` requires its own correction batch.

## Use a local component

A local estimator, preprocessor, calibrator or postprocessor implements the corresponding public contract. A sampler implements `sample(batch, seed)`. Pass the instances directly. A local metric can consume any named output. For example, this error rate scores the thresholded labels on the unweighted validation batch.

```python
def error_rate(actual, label):
    return actual.ne(label).mean()

error = ml.Metric("error_rate", error_rate, input="label", direction="min")
errors = ml.PipelineEvaluator([error]).evaluate(result.pipeline, validation)
print(errors.metrics)
```

The existing `ml.Evaluator` remains the base class for a business evaluator with `evaluate(batch, predictions) -> Report`. Its instances can be passed alongside scalar metrics in `PipelineEvaluator`. Local objects need no decorator, import package or project catalog. To expose one to an agent, follow the [project registration rules](components.md#project-registry).

## Save and reload a standalone file

```python
from pathlib import Path

path = Path("visits.tar.gz")
digest = result.pipeline.save(path)
restored = ml.load_pipeline(path, trusted_sha256=digest)
pd.testing.assert_frame_equal(
    predictions.fields, restored.predict(validation.X).fields, check_exact=True
)
```

`ml.save_pipeline(result.pipeline, path)` is equivalent. Keep the returned SHA-256 in an independent trusted record. A checksum computed from an incoming file does not establish its origin. Loading checks the trusted digest, archive manifest, active runtime, class identities, schema and serializer versions before returning the fitted pipeline. Only load models from a trusted producer. Some codecs deserialize Python objects.

Standalone files support built-in prediction stages in a matching installed environment. Custom training samplers and metrics stay outside the file. Saving a predictor with a local custom stage raises an error before writing. For portable custom prediction code, export the component in a project package, train through the managed workflow and use `project.load` with the retained wheel. The existing `ml.load` and managed run trust rules are unchanged.
