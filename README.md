# machine-learning-lib

Train and evaluate a model from a project recipe, inspect its results in DuckDB, and reload the fitted pipeline with the exact project code used for training. The local release supports mixed feature groups, classification and regression. Projects supply their own components through a Python package.

## Try the local fixture

Use Python 3.11 on a POSIX system with `venv` and `ensurepip`. From the checkout root, install the pinned dependencies and copy the synthetic project to a writable directory.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/py311-test.lock
python -m pip install --no-build-isolation --no-deps .
export ML_PROJECT="$(mktemp -d)/example"
cp -R tests/fixtures/example "$ML_PROJECT"
ml components --kind estimator
ml validate example.baseline --show-resolved --request-id demo
ml run example.baseline --request-id demo --json
```

Setup needs access to the pinned packages or a populated package cache. Training, inspection and reload work offline. The first run prepares a private environment in `~/.cache/machine-learning-lib`. Set `ML_CACHE_DIR` to change that location. Validation prepares the environment and checks the data without reserving a run.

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

A request ID identifies one resolved request. Repeating it returns the same run. Changing the request under that ID fails. Use a new ID for another training run. After a failed fit, pass `retry_failed=True` or `--retry-failed` with the original ID to retry.

Use the printed run ID in place of `RUN_ID` below.

```sh
ml inspect RUN_ID --json
ml run example.baseline --task evaluate --source RUN_ID --json
ml export RUN_ID predictions --format csv
ml export RUN_ID model
```

The project database holds the model and output tables. Export creates standalone files. Default loading checks the current interpreter and installed wheel without modifying the environment. Isolated loading starts a private worker with the retained wheel. File and S3 loads require a matching trusted project record. The [release rehearsal](tests/releases/test_rehearsal.py) uses a separate approved manifest.

## Choose a model

The same pipeline owns preprocessing, estimation, optional calibration and ordered postprocessors for binary classification, multiclass classification and regression. The core install includes logistic regression, linear regression and random forests. For a native booster or neural network, install the matching extra in your training environment before running the project.

```sh
python -m pip install --no-build-isolation '.[catboost]'
```

The other extras are `lightgbm`, `xgboost` and `torch`. Use an explicit adapter such as `catboost_classifier` or `catboost_regressor`. The short name `catboost` selects the matching adapter from the recipe's `problem`. Use `ml components --kind estimator --json` to see the class paths and supported problems.

The [model guide](docs/models.md) covers feature handling, stopping metrics, held-out correction, the tabular MLP, FT-Transformer and project-defined networks.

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

- [Local release checks and next assignments](docs/checkpoint.md)
- [Run the offline test suite](tests/README.md)
- [Library design](docs/design.md)
- [Component contracts](docs/components.md)
- [Shared component review for Fortify and PC Factory](docs/component-review.md)
- [Implementation plan](docs/implementation.md)
