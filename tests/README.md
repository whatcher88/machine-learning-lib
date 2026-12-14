# Shared contract fixtures

From the checkout root in a fresh Python 3.11 environment, install the package and test extra. With a populated uv cache the full sequence runs offline.

```sh
uv venv --offline --python 3.11 .venv
source .venv/bin/activate
uv pip install --offline -e '.[test]'
python -I -c 'import machine_learning_lib'
python -m pytest tests/contracts
```

Treat `fixtures/example/` as read-only. Request these pytest fixtures from [conftest.py](conftest.py) in assignment tests.

- `example_project` copies the whole buildable project to a fresh temporary directory. Its import root is `example_project / "src"`.
- `example_request` is the expected resolved `example.baseline` train request for that copy. The dataset URI is absolute. Use the same request ID when comparing plans.
- `example_expected` contains the ordered partition keys, excluded keys and hand-calculated predictions and score. The January 2026 snapshot has one row per day and observed outcomes through January 15. The one-day horizon excludes January 6 and 10 at the validation and test boundaries.
- `example_batches` selects train, validation and test rows by those keys. The pandas index carries row identity. Only visits and price enter the model. Observed units stay in evaluation context.
- `example_predictions` contains positive-class probabilities before the transform. The transform doubles them to predict units. The mean absolute error is 0.75 units.
- `memory_files` implements both model byte interfaces. `example_result` and `sample_archive` supply a scored result and opaque gzip tar bytes for storage tests. The sample has no trained model or verified manifest.
