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

## Development

- [Milestone 1 checks and next assignments](docs/checkpoint.md)
- [Run the offline test suite](tests/README.md)
- [Library design](docs/design.md)
- [Component contracts](docs/components.md)
- [Implementation plan](docs/implementation.md)
