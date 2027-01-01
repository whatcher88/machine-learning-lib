# One visits model through YAML and Python

For agent experiments, use the project recipe and the JSON CLI. The project owns the snapshot, split rules, effective configuration, run ID, result tables and verified model. A project author implements a [custom component](components.md#project-registry) in Python once and exports it from its category. Agents can then select that component and change its parameters in YAML.

Developers can use the same pipeline, trainer and scorer directly with keyed pandas data. Start with the [three-problem notebook](../examples/pipeline_problems.ipynb) to fit binary, multiclass and regression models with the core installation. This path creates no project, task, worker or result database. The [CatBoost notebook](../examples/train_catboost.ipynb) constructs the synthetic data from scratch. The [comparison notebook](../examples/compare_models.ipynb) names each candidate explicitly so that both CatBoost depths and a random forest retain independent results. The [project component notebook](../examples/project_component.ipynb) shows the handoff from Python to YAML using only the core wheel.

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

When a [leaderboard file](experiments.md#a-file-with-a-metrics-block) names `segments`, which are parts of the rows given by a condition, `ml.segments(project=folder)` returns each ranked entry by segment for the primary metric, or for `metric="..."`. `ml.segments(project=folder, entry=["RUN_ID"])` returns every metric of the named entries. Both return the same data as [`ml segments`](experiments.md#read-the-scores-by-segment), and both first score, from the saved predictions, the entries that lack scores.

## Choose a problem

Use one `ml.Pipeline` for every model. The estimator learns from transformed features. The problem defines how to interpret the target and the prediction. For example, the same `CatBoostClassifier` can estimate one positive-class probability or produce an ordered matrix of probabilities. A regressor predicts a numeric value.

| YAML `problem` | Python `problem=` | Output of `pipeline.predict(X)` |
| --- | --- | --- |
| `binary` | `ml.BinaryClassification(positive_class="buy")` | `.probability` for `"buy"` |
| `multiclass` | `ml.MulticlassClassification(classes=["none", "one", "several"])` | `.probabilities` in that order |
| `regression` | `ml.Regression(units="items", scale="original")` | `.value` in items |

Use a name such as `problem="binary"` for the defaults. The binary positive class defaults to `1`. Both classification problems accept an ordered `classes` sequence. If omitted, the pipeline learns the order from the training labels. Inspect `pipeline.problem` for the YAML name, `pipeline.problem_definition` for the configured object and `result.pipeline.output_schema` for the fitted class order or units.

## Fit the same CatBoost model directly

This example reads the fixture's Parquet file from the checkout root. Only the data file and the CatBoost extra are needed. Import estimators from their framework packages and feature transforms from `pipeline.preprocessors`. The root namespace exposes the shared contracts, pipeline, problem definitions, trainer and evaluation API. Each of 17 days has 200 sessions with immediate outcomes. Keep the original session IDs on every batch.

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
from machine_learning_lib.pipeline.calibrators import Platt
from machine_learning_lib.pipeline.estimators.catboost import CatBoostClassifier
from machine_learning_lib.pipeline.postprocessors import Threshold
from machine_learning_lib.pipeline.preprocessors import ConstantImputer, Imputer, RareCategories
from machine_learning_lib.training import RandomUnderSampler

rows = pd.read_parquet("tests/fixtures/visits/visits.parquet").set_index("id")

def batch(start, stop):
    frame = rows.iloc[start:stop]
    return ml.Batch(frame[["visits", "channel"]], frame.converted)

train_data, stopping_data = batch(0, 1800), batch(1800, 2200)
calibration_data, validation = batch(2200, 2600), batch(2600, 3000)

pipeline = ml.Pipeline(
    problem=ml.BinaryClassification(positive_class=1),
    preprocessors=[
        ml.ColumnGroup(["visits"], [Imputer(strategy="median")]),
        ml.ColumnGroup(["channel"], [
            ConstantImputer(value="unknown"),
            RareCategories(min_count=6),
        ]),
    ],
    estimator=CatBoostClassifier(
        iterations=150, depth=4, learning_rate=0.08, eval_metric="log_loss"
    ),
    calibrator=Platt(),
    postprocessors=[Threshold(cutoff=0.30)],
)
trainer = ml.Trainer(
    seed=42, patience=12, sampler=RandomUnderSampler(minority_to_majority=0.5)
)
result = trainer.fit(
    pipeline,
    train_data=train_data,
    stopping_data=stopping_data,
    calibration_data=calibration_data,
)
evaluator = ml.PipelineEvaluator(
    metrics=[binary_log_loss, roc_auc, brier_score], segments=["channel"]
)
report = evaluator.evaluate(result.pipeline, validation)
predictions = report.predictions
print(result.sampling, result.best_iteration, result.duration_seconds)
print(result.history, result.feature_importance)
print(report.metrics, report.segments)
print(predictions.fields.head())
```

**There is one calibration step.** `calibrator=Platt()` selects the algorithm. `calibration_data` supplies the labeled rows used to fit it. After CatBoost selects its checkpoint using `stopping_data`, it scores all 400 calibration rows. Platt learns the relationship between those scores and the observed labels. At prediction time `raw_probability` holds the original output, `probability` holds the calibrated result and `Threshold` derives `label` from `probability`. Omit both `calibrator` and `calibration_data` to skip calibration. Use `correction_data` only for a separate learned postprocessor.

On this fixture the sampler keeps 642 negatives and all 321 positives. The managed score `validation/binary_log_loss` and the direct score `report.metrics["binary_log_loss"]` are both about 0.461475 on the pinned CPU environment. The [parity tests](../tests/api/test_native_parity.py) compare the keyed outputs and scores after reload. They also exercise a core-only logistic regression variant.

## Fit and evaluation contracts

- `Batch(X, y, sample_weight=..., context=..., inference_context=...)` requires the same keys in the same order. Use stable unique indices across disjoint fit, stopping, calibration and optional `correction_data` batches. Direct callers choose the holdouts and ensure outcome maturity. The managed planner uses the recipe to enforce time boundaries and label horizons. Keep evaluation rows separate in both cases.
- `Trainer.fit` always fits a private copy of the unfitted pipeline, including when given a resolved `TrainerSpec`. Use `result.pipeline` to predict. Reuse the recipe, trainer and evaluator across candidates. Every stage occurrence and sampler must support deep copying. Trainers built from direct options request histories and native importance by default. With a resolved policy, the caller selects diagnostics. An unsupported table returns `None` on the result and a reason in `result.diagnostics`. Selected iterations and epochs are one-based. Models without a selected checkpoint return `None`. The duration covers the fit and requested diagnostics.
- **Migrating in-place calls.** If you previously called `Trainer(spec).fit(model, train)` and then predicted on `model`, use `result = trainer.fit(model, train)` followed by `result.pipeline.predict(X)`. To fit a fresh object in place exactly once, call `trainer.fit_in_place(model, train)`. Both methods return a `FitResult` with the diagnostics mapping interface. The managed task owns a fresh pipeline and uses the explicit in-place path. A project trainer selected by `trainer.name` may return a `FitResult` or fit the supplied model and return diagnostics.
- **Migrating pipeline constructors.** The older `BinaryPipeline(...)`, `MulticlassPipeline(...)` and `RegressionPipeline(...)` calls construct a `Pipeline`. Move target options into `problem=` as [shown above](#choose-a-problem). For type checks use `isinstance(model, ml.Pipeline)` and inspect `model.problem`. The old constructor names are functions. Both fit methods still accept `train`, `stopping`, `calibration` and `correction` as aliases. Passing both names for one batch raises `TypeError`. Declare the positive class on the problem. A conflicting `Trainer(positive_class=...)` raises `ValueError`.
- Use [column groups](models.md#prepare-mixed-features) for all three problems. Encode categories for scikit-learn and keep strings for native categorical adapters.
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

## Expose a component to agents

The [project component notebook](../examples/project_component.ipynb) creates a temporary project with a Python class in `src/visits_ml/postprocessors/expected_units.py`. The author decorates it with `@register.postprocessor("expected_units")` and exports it from `postprocessors/__init__.py`. The project declares `components.package: visits_ml`. An agent can now run `ml components --kind postprocessor --json` and select it in YAML.

```yaml
pipeline:
  postprocessors:
    - name: expected_units
      parameters: {units_per_sale: 2.0}
```

Changing only `units_per_sale` changes expected units and preserves classifier probabilities. Inspect the saved predictions for both run IDs to verify the change. Replaying the first run uses its original configuration and retained project wheel.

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

For a direct recipe, parameter edits before fitting belong to the next fit. A decision cutoff can also change after fitting because the threshold uses no training data. Supply a fresh recipe and fit again when changing a learned transformation or estimator.

```python
result.pipeline.postprocessors[0].cutoff = 0.50
updated = result.pipeline.predict(validation.X)
pd.testing.assert_series_equal(updated.probability, predictions.probability)
assert updated.fields.label.eq(updated.probability.ge(0.50)).all()

tuned_path = Path("visits-cutoff-050.tar.gz")
tuned = ml.load_pipeline(tuned_path, trusted_sha256=result.pipeline.save(tuned_path))
pd.testing.assert_frame_equal(updated.fields, tuned.predict(validation.X).fields, check_exact=True)
```

`ml.save_pipeline(result.pipeline, path)` is equivalent. Keep the returned SHA-256 in an independent trusted record. A checksum computed from an incoming file does not establish its origin. Loading checks the trusted digest, archive manifest, active runtime, class identities, schema and serializer versions before returning the fitted pipeline. Only load models from a trusted producer. Some codecs deserialize Python objects.

Standalone files support built-in prediction stages in a matching installed environment. A file saved with an earlier wheel requires that exact installation, even if both wheels have the same version and archive format. Custom training samplers and metrics stay outside the file. Saving a predictor with a local custom stage raises an error before writing. For portable custom prediction code, export the component in a project package, train through the managed workflow and use `project.load` with the retained wheel. The existing `ml.load` and managed run trust rules are unchanged.

## Join saved models in a package

A package joins the numbers of several models with a formula and returns one table. Give it fitted pipelines, or references to saved models that `ml.load` accepts.

```python
with ml.Package(
    models={"chance": "duckdb://results/RUN_A/model", "units": "duckdb://results/RUN_B/model"},
    join="chance * max(units, 1)",
) as package:
    out = package.predict(rows)

print(out.fields)      # One column for each model, then value.
print(out.value)       # The forecast: the formula worked out on each row.
print(package.inputs)  # The input columns that the rows must have.
```

A join with named numbers is a mapping. `ml.Package(models=..., join={"formula": "where(chance < sells_from, 0, units)", "parameters": {"sells_from": 0.4}})` reads `sells_from` from the parameters. A package of one model needs no join.

| A formula can use | Example |
|---|---|
| The name of a model, for its main number | `units` |
| Numbers and `+ - * /` | `chance * units` |
| A floor or a cap | `max(units, 1)`, `min(units, 50)` |
| A choice, with one comparison | `where(chance < 0.4, 0, units)` |
| A named number, set under `parameters` | `sells_from` |

- **Each column is the main number of a model.** That is the probability of a binary model, the value of a regression and the likeliest class of a multiclass model, whose classes must be numbers. Every column is a float, so class 4 shows as 4.0.
- **A row without a number stops the run.** The package raises `ValueError` when a model or the formula gives a value that is not finite. A missing forecast never counts as zero. A division by zero counts as missing, so `min`, `max` or a comparison cannot hide it. Keep it out of a row with `where(stock == 0, 0, units / stock)`.
- **A model given by reference opens in its own process** and is closed with the package. Pass `isolated=False` to open it in the current process, which then needs the model's exact packages. A model given as an object stays open.

A formula is read as text and nothing in it runs as code.

### Save a package with its models

A project keeps each package in a small file, `packages/NAME.yaml`. The file has only the models and the join. It names no data, no trainer and no task.

```yaml
# packages/two-models.yaml
models:
  chance: duckdb://results/RUN_A/model
  units: duckdb://results/RUN_B/model
join: "chance * max(units, 1)"
```

A model of another project in the same repository is named by its folder and run, as in `../other_folder/RUN_ID`. A join with named numbers is written as `formula` and `parameters`. A package of one model needs no join.

```sh
ml package two-models --project .
```

```python
project = ml.project(".")
saved = project.package("two-models")       # The same as the command.
print(saved.version, saved.sha256)

with project.load("two-models", isolated=True) as package:
    out = package.predict(rows)
```

- **`ml package` opens every model once, then saves.** It saves one document with the join and the SHA-256 of each model, and a copy of each model, in the results of the project. A package that cannot open is not saved.
- **A saved package always gives the same numbers.** `load` opens the newest saved version from its own copies of the models, and checks every SHA-256 first.
- **An edited file counts only after `ml package` runs again.** That adds a version and keeps the old one. An unchanged file adds nothing.
- **A regression must predict in its own units.** A model whose scale is not `original` is refused.

`ml package` trains nothing and computes no metric.

### Enter a leaderboard with a package or one model

A folder whose `leaderboard.yaml` has a `dataset` and a `metrics` block ranks three kinds of entry on the same rows:

| The entry | How it enters |
|---|---|
| A config of the folder | `ml run CONFIG` |
| A saved package | `ml evaluate NAME`, after `ml package NAME` |
| One saved model of another folder | `ml evaluate ../other_folder/RUN_ID` |

One model needs no package. Name it by the path of its project folder and its run, from the folder of this project. A run of the folder itself is `./RUN_ID`.

```sh
ml package two-models --project .
ml evaluate two-models --project .
ml leaderboard --project .
```

```python
project = ml.project(".")
run = project.evaluate("two-models")          # The same as the command.
print(run.metrics["test/rmse"])
print(run.diagnostics["entry"])               # What entered: the models and the join.
```

- **The dataset is the one of the folder's leaderboard.** `ml evaluate` has no option for data. The leaderboard file names the rows, the answer and the metrics, and each model says which columns it reads. A model that needs a column the dataset lacks is refused before any model opens.
- **The leaderboard scores the entry.** `ml evaluate` trains nothing and computes no metric of its own. The entry forecasts every test row, and the leaderboard measures it as it measures every other entry.
- **The run keeps what entered.** Its name is the package name, or the folder and the run of the model. `diagnostics["entry"]` has the version of the package, the join, and the SHA-256 and the run of each model. `ml leaderboard` shows the models and the join in the row of the entry, with its kind: `package`, `model` or `saved forecast`.
- **An entry is measured by segment like a config.** `ml segments` scores its saved predictions in the segments of the leaderboard file.
- **An edited package file is refused** until `ml package` saves it again. A number in the leaderboard always belongs to a saved version. A model that the file names by a file or an S3 address is compared by its SHA-256, so other bytes at the same address are refused too.
- **`--score-on validation` scores the validation rows.** Use it to choose a cutoff or a formula. Such a run is never ranked.
- **One regression model must predict in its own units,** as in a package. A model whose scale is not `original` is refused.
- **Every model must open on this machine.** A saved model opens on the kind of machine and the Python version that trained it. `ml evaluate` runs with a local profile only.

`ml evaluate` takes the options of `ml run` for the request ID, the agent, the experiment and the budgets. Each call is a new entry unless it repeats a request ID.
