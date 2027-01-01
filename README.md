# machine-learning-lib

**[Interactive HTML guide](docs/guide.html)** — Download and open this file in a browser. Quickstart walks through one shopping session, the YAML that defines the model, and the same training request in the terminal, in Python or through a coding agent. The guide works offline and includes a downloadable [storefront project](examples/storefront) with 3,400 synthetic sessions.

**For experiments, start with project YAML and the JSON CLI.** Agents can discover components, edit a recipe, validate its resolved plan, run a task and inspect the recorded results by ID. Project authors implement and [export custom components](docs/components.md#project-registry) once. Agents can select and tune them by name without writing Python.

Developers can also [train the same model in a notebook](docs/python.md) with keyed data and Python objects. Both paths use the same preprocessing, estimators, fit order, metrics and model codecs for binary classification, multiclass classification and regression.

## Install and import

### Use the library in another repository

While the API is evolving, install directly from GitHub. Use a Python 3.11 virtual environment on Linux or macOS with Git available. From your own repository, run the following to try the latest `main`.

```sh
python -m pip install "machine-learning-lib @ git+https://github.com/whatcher88/machine-learning-lib.git@main"
ml --help
```

Use underscores in the Python import.

```python
import machine_learning_lib as ml

trainer = ml.Trainer(seed=42)
```

### Pin a revision for your team

**Pin a full commit SHA in your dependency file** so new installations use the same library code as your tests. The examples below use the [revision verified on SageMaker](https://github.com/whatcher88/machine-learning-lib/commit/8886d05ed91cbebed848cc085588bd424799749e). Choose the format your repository already uses.

For `requirements.txt`, add this line and run `python -m pip install -r requirements.txt`.

```text
machine-learning-lib @ git+https://github.com/whatcher88/machine-learning-lib.git@8886d05ed91cbebed848cc085588bd424799749e
```

For `pyproject.toml`, add the requirement to the existing `[project].dependencies` array and run `python -m pip install .` from your project root.

```toml
[project]
dependencies = [
    "machine-learning-lib @ git+https://github.com/whatcher88/machine-learning-lib.git@8886d05ed91cbebed848cc085588bd424799749e",
]
```

If your project builds with Hatchling, enable Git dependencies in the same file before installing.

```toml
[tool.hatch.metadata]
allow-direct-references = true
```

For optional dependencies, change the name before the first `@` to `machine-learning-lib[aws,catboost]` or the [extras](pyproject.toml) you need. To adopt a newer revision, update the SHA, refresh your dependency lock if you use one, and test in a fresh environment. Development commits can share the same package version.

## Chart saved results

Install the `charts` extra to [plot a completed run or local CSV and Parquet data](docs/charts.md). The CLI returns a PNG for chat and offline interactive HTML. PNG export uses Chrome or Chromium.

```sh
ml chart RUN_ID --list --json
ml chart RUN_ID learning_curve --json
```

## Try the local fixture

Use Python 3.11 on a POSIX system with `venv` and `ensurepip`. From the checkout root, install the pinned dependencies and copy the synthetic project to a writable directory.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/py311-test.lock
python -m pip install --no-build-isolation --no-deps .
export ML_PROJECT="$(mktemp -d)/example"
cp -R tests/fixtures/example "$ML_PROJECT"
ml components --kind estimator --json
ml validate example.baseline --show-resolved --request-id demo --json
ml run example.baseline --request-id demo --json
```

Setup needs access to the pinned packages or a populated package cache. Training, inspection and reload work offline. The first run prepares a private environment in `~/.cache/machine-learning-lib`. Set `ML_CACHE_DIR` to change that location. Validation prepares the environment and checks the data without reserving a run.

Read the returned `run_id` and substitute it for `RUN_ID`. The project database in DuckDB records the resolved recipe, input and runtime identities, metrics, tables and model. Use a new request ID after a recipe change.

```sh
ml inspect RUN_ID --json
ml table RUN_ID predictions --json
ml run example.baseline --task evaluate --source-run-id RUN_ID --json
```

The [visits walkthrough](docs/python.md#run-a-managed-experiment) shows how to switch from CatBoost to LightGBM in YAML, inspect both runs and replay the original result.

### Retrieve a managed run from Python

In the same shell, use Python to retrieve the CLI run and evaluate the saved model.

```python
import pandas as pd
import machine_learning_lib as ml

project = ml.project()
result = project.run("example.baseline", request_id="demo")
print(result.run_id, result.metrics)
predictions = result.table("predictions")
rows = pd.read_parquet(project.root / "data/rows.parquet").set_index("id")
X = rows.loc[predictions.index, ["visits", "price"]]
with project.load(result.model_uri, isolated=True) as model:
    pd.testing.assert_frame_equal(model.predict(X).fields, predictions, check_exact=True)

report = project.run("example.baseline", task="evaluate", source=result.run_id)
assert report.metrics == result.metrics and report.model_uri is None
```

A request ID identifies one resolved request. Repeating it returns the same run. Changing the request under that ID fails. Use a new ID for another training run. After a failed fit, pass `retry_failed=True` or `--retry-failed` with the original request ID. This creates a new run ID and preserves the failed attempt.

Use the printed run ID in place of `RUN_ID` below.

```sh
ml export RUN_ID predictions --format csv
ml export RUN_ID model
```

The project database holds the model and output tables. Export creates standalone files. Default loading checks the current interpreter and installed wheel without modifying the environment. Isolated loading starts a private worker with the retained wheel. File and S3 loads require a matching trusted project record. The [release rehearsal](tests/releases/test_rehearsal.py) uses a separate approved manifest.

## Prepare a dataset once and train several configs

Put a `dataset.py` next to `mlproject.yaml` when the training rows need code, such as filters that use an earlier model. Its `prepare()` function returns a DataFrame with a unique `row_id`, a `partition` (`train`, `validation` or `test`) and a `label`.

```python
"""Units sold, among the rows that the first model expects to sell."""
import machine_learning_lib as ml


def prepare(uri: str, first_model: str, chance_min: float = 0.5):
    rows = ml.read_parquet(uri).set_index("row_id", drop=False)
    chance = ml.load(first_model, isolated=True).predict(rows).probability
    return rows[chance >= chance_min].assign(label=rows["units"])
```

The parameters become terminal options. Annotate each one as `str`, `int`, `float` or `bool`.

```sh
ml task prepare --project second --uri s3://my-bucket/rows --first-model ../first/RUN_ID
```

The command prints the `source` of the new dataset. Copy it into each config that trains on these rows. The features are the only other thing to declare.

```yaml
dataset:
  source: {uri: s3://my-models/units/datasets/dataset_2f2a51738394423a/rows.parquet}
  features: [price, stock]
```

```sh
ml run mae --project second
ml run rmse --project second
```

- Models that use the same settings can [share one `mlproject.yaml`](docs/design.md#several-models-with-the-same-settings) in the folder above them.
- `ml task prepare` saves the rows once under an ID made from their content, with the parameters, a copy of `dataset.py` and the date. They go to `datasets/` in the `s3_prefix` of the project's SageMaker profile, wherever the command runs.
- A project without a SageMaker profile keeps the rows in its `dataset.duckdb`. The source is then `{parameters: {database: dataset.duckdb, relation: DATASET_ID}}`.
- The key, label and partitions come from the saved columns. A config can still choose its own rows, such as `train: "(partition == 'train' and store == '2') or partition == 'validation'"`.
- Training downloads the file once to the shared cache. It does not run `dataset.py` or load the earlier models.
- `ml run` refuses to evaluate a model on another prepared dataset than its own. Use `--source-run-id` to score an older run after the config changes.
- `ml.read_parquet()` accepts a local or `s3://` file or folder. It keeps S3 files in the shared cache and downloads only new or changed ones. S3 needs the `aws` extra.
- `../first/RUN_ID` is a run of the project in that folder, relative to the current project. Keep `isolated=True` so that the model still loads after you update the library.
- `predict()` finds its features by name, so the table can have other columns.

Add `--profile` with the name of a SageMaker profile to prepare the rows there. The command starts one billable job, waits for it and prints the same `source`.

```sh
ml task prepare --project second --profile sagemaker --uri s3://my-bucket/rows \
  --first-model s3://my-models/units/projects/first/runs/RUN_ID/model.tar.gz
```

- The job uses the profile's instance, image and time limit. It gets `dataset.py`, the project settings and the parameters, and cannot see other local files.
- Give earlier models by their S3 address. `ml.load()` compares the model with the record that its SageMaker run saved next to it, and accepts only the bucket in the project's own `s3_prefix`.
- Train the earlier models with the same image. A model needs the library build that trained it, and an image holds one build.

## Cross-validate the same recipe

The [example template](tests/fixtures/example/templates/example.baseline.yaml) declares two forward folds. In the quickstart shell, request a separate run. Use its returned ID for `CV_RUN_ID`.

```sh
ml validate example.baseline --task cross_validation --show-resolved --json
ml run example.baseline --task cross_validation --request-id demo-cv --json
ml table CV_RUN_ID folds --json
```

Read that run from Python with the same request ID.

```python
import machine_learning_lib as ml

cv = ml.run("example.baseline", task="cross_validation", request_id="demo-cv")
print(cv.table("folds"))
print(cv.headline.metric, cv.headline.value, cv.headline.std)
```

Each fold fits its own pipeline. Both score the same four test rows. The result reports the mean of the two test scores and their sample standard deviation. Use `train` to produce a loadable model. See [fold planning and results](docs/experiments.md) for the splitters, CatBoost example and table fields.

## Run a project on SageMaker

Use the [cloud workflow](docs/cloud.md) to prepare a synthetic local reference, build and publish a project image, or recover a job by run ID. In a configured project, `ml validate` works offline and `ml submit --dry-run` checks the selected AWS resources without staging data or starting a job. The [parity example](examples/cloud_parity.py) compares imported metrics and keyed predictions with the local fit.

## Group runs by experiment

Every managed run belongs to one experiment. A single run creates its own by default. To test one question across tasks, reuse `--experiment-id` and choose a fresh `--request-id` for each task. The [experiment guide](docs/experiments.md#one-question-across-several-runs) covers budgets, retries and recording a conclusion.

```sh
ml experiments --json
ml experiment EXPERIMENT_ID --json
ml runs --experiment-id EXPERIMENT_ID --json
```

## Compare experiments on a leaderboard

Use the same writable example project. The [search template](tests/fixtures/example/templates/example.search.yaml) declares a validation grid. The [units leaderboard](tests/fixtures/example/leaderboards/units.yaml) pins the reference recipe and the shared test population. A model folder can also hold its own `leaderboard.yaml`. Then every config of the folder is on it and `ml leaderboard` needs no name. If the file has a `metrics` block, read the metrics and the gates there, not in the config. Such a file can also name `segments`, which are parts of the rows given by a condition. Every run is then scored in each one, and `ml segments` shows the leaderboard by segment. See the [competition rules](docs/experiments.md#competition-rules) and [the scores by segment](docs/experiments.md#read-the-scores-by-segment).

```sh
ml run example.search --agent baseline --request-id units-train --json
ml validate example.search --task validation_curves --agent search --request-id units-grid --json
ml run example.search --task validation_curves --agent search --request-id units-grid --json
ml leaderboard units --json
```

Three candidates each fit two folds. Only the validation winner scores the four shared test rows. The [experiment walkthrough](docs/experiments.md#compare-the-search-with-training) shows how to compare the two run IDs, inspect the winning folds, record a finding and recover a pending publication. [Shared agent skills](docs/experiments.md#agent-workflows) use the same YAML and CLI. Runs sent to W&B can be ranked and compared in [one local HTML page](docs/dashboard.md) with `ml dashboard --open`.

A forecast made of several saved models enters the same leaderboard as one entry. `ml package NAME` saves the models with the formula that joins them, and `ml evaluate NAME` scores that package on the rows of the folder's leaderboard. See [Join saved models in a package](docs/python.md#join-saved-models-in-a-package).

## Choose a model

The same pipeline owns preprocessing, estimation, optional calibration and ordered postprocessors for binary classification, multiclass classification and regression. The core install includes logistic regression, linear regression and random forests. For a native booster or neural network, install the matching extra in your training environment before running the project.

```sh
python -m pip install --no-build-isolation '.[catboost]'
```

The other extras are `lightgbm`, `xgboost` and `torch`. Use an explicit adapter such as `catboost_classifier` or `catboost_regressor`. The short name `catboost` selects the matching adapter from the recipe's `problem`. Use `ml components --kind estimator --json` to see the class paths and supported problems.

The [model guide](docs/models.md) covers feature handling, stopping metrics, held-out correction, the tabular MLP, FT-Transformer and project-defined networks.

## Work directly in Python

The [task walkthrough](docs/task-examples.md) runs all nine tasks through the JSON CLI and managed Python. Its [native Python example](examples/native_tasks.py) shows the training and validation loops directly, including Optuna tuning, learning curves and feature selection.

Start with [one pipeline, three questions](examples/pipeline_problems.ipynb) to fit binary, multiclass and regression models with the core installation. The [native Python guide](docs/python.md#choose-a-problem) uses `Pipeline`, `Trainer` and `PipelineEvaluator` without a task or project.

The [single-model notebook](examples/train_catboost.ipynb) trains, scores and reloads a CatBoost classifier. The [manual comparison](examples/compare_models.ipynb) keeps two CatBoost depths and a forest in separate named results. Both notebooks generate synthetic data and use the CatBoost extra.

The [project component notebook](examples/project_component.ipynb) uses just the core wheel. Write and register a postprocessor, change its parameters in YAML, inspect the two managed runs and replay the first one.

## Add a report to a saved run

In the quickstart shell, use the training run ID for `RUN_ID`. Save the following file as `$ML_PROJECT/visits.yaml`.

```yaml
segments:
  Visits:
    low: "visits < 5"
    high: "visits >= 5"
```

```sh
ml run example.baseline --task evaluate --source-run-id RUN_ID --segments-file visits.yaml --json
ml table REPORT_ID segments --dimension Visits --json
```

Replace `REPORT_ID` with the ID returned by the evaluation. This creates a linked report using the saved plan, model, project wheel and original snapshot. It checks that the overall score is unchanged. For scoring a different snapshot, use `--source` with the current evaluation recipe.

## Development

From a checkout, `python -m pip install .` installs the current code. To build a wheel and source archive for another environment, run the following from the repository root in a clean build environment.

```sh
python -m pip install "hatchling>=1.27"
python -m hatchling build
python -m pip install dist/machine_learning_lib-*.whl
python -m pip check
```

- [Milestone 4 cloud workflow and verification](docs/cloud.md)
- [Local release checks and next assignments](docs/checkpoint.md)
- [Run the offline test suite](tests/README.md)
- [Library design](docs/design.md)
- [Component contracts](docs/components.md)
- [Shared component review for Fortify and PC Factory](docs/component-review.md)
- [Implementation plan](docs/implementation.md)
