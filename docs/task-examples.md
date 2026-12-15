# Run the same tasks as an agent or in Python

The [example recipe](../tests/fixtures/example/templates/example.search.yaml) predicts whether a sale occurs, then multiplies the probability by two to estimate units. The objective is mean absolute error (MAE) in units. Lower is better.

- [Native Python](#native-python) exposes each fit, prediction and validation loop. It reads the synthetic data directly.
- [Agent workflow](#agent-workflow) uses the JSON CLI to validate requests and save runs.
- [Managed Python](#managed-python) uses `ml.run()` with the same project and request IDs as the CLI.

Start in the checkout root with the [quickstart environment](../README.md#try-the-local-fixture) active. Install the optional dependencies for `tune` once.

```sh
python -m pip install -r requirements/py311-optuna.lock
```

## Native Python

Run [native_tasks.py](../examples/native_tasks.py) to try all nine tasks without a project, YAML or a results database. The import path makes the fixture's [expected units](../tests/fixtures/example/src/example_ml/postprocessors/units.py) and [error metric](../tests/fixtures/example/src/example_ml/evaluators/units.py) available as Python classes.

```sh
PYTHONPATH=tests/fixtures/example/src python examples/native_tasks.py
```

To explore one calculation at a time, start `PYTHONPATH=tests/fixtures/example/src python` from the checkout root. These helpers use the public `ml.Pipeline`, `ml.Trainer` and `ml.PipelineEvaluator` APIs. The fixture has one row per day. The gaps leave one day for the outcome to become known.

```python
import pandas as pd
import machine_learning_lib as ml
from example_ml.evaluators import UnitErrors
from example_ml.postprocessors import ExpectedUnits
from machine_learning_lib.pipeline.estimators.sklearn import LogisticRegression
from examples.native_tasks import batch, cross_validate, report

rows = pd.read_parquet("tests/fixtures/example/data/rows.parquet").sort_values("day").set_index("id")
features = ["visits", "price"]
training, test = rows.iloc[:5], rows.iloc[10:]
recipe = ml.Pipeline(
    problem="binary",
    estimator=LogisticRegression(C=1.0),
    postprocessors=[ExpectedUnits(units_per_sale=2.0)],
)
model = ml.Trainer(seed=42).fit(recipe, batch(training, features)).pipeline
scores = ml.PipelineEvaluator([UnitErrors()]).evaluate(model, batch(test, features))
print(scores.predictions.fields, scores.metrics)

folds = [(rows.iloc[:2], rows.iloc[3:6]), (rows.iloc[:5], rows.iloc[6:9])]
validation_mae, models = cross_validate(folds)
print(validation_mae, len(models))

curve = {C: cross_validate(folds, C=C) for C in [0.1, 1.0, 10.0]}
report("validation_curves", curve, test)
```

Each call to `cross_validate` returns a validation mean and the two fitted models. The curve fits six models. `report` picks `C=1.0` by validation MAE (about 0.36388), then averages the two models’ test errors (about 0.47913). A separate single fit scores about 0.46752.

The script shows the calculations in memory for this small dataset. It keeps the candidate models for inspection. In a managed run, the [experiment runner](components.md#how-the-task-loops-fit-together) retains the selected models for testing and the backend saves results.

## Agent workflow

For the CLI and managed Python examples, make a fresh, writable copy of the project. Its profile is local and it has no external tracker.

```sh
export ML_PROJECT="$(mktemp -d)/example"
cp -R tests/fixtures/example "$ML_PROJECT"
ml components --kind task --json
```

Here is a prompt for an agent with access to that shell and the [experiment skill](../.agents/skills/ml-experiment/SKILL.md).

> Use the JSON CLI to run `example.search` in `ML_PROJECT` locally. Use `--experiment-id walkthrough-01` and `--hypothesis "How does the baseline behave across tasks?"` for all nine tasks. Set `--agent walkthrough`, `--no-leaderboard` and a request ID of `demo-<task>` for each task. Validate each request first and check the backend and outputs. Stop on failure or if the backend is remote. Leave the source fixture unchanged.
>
> Run `train` once, then `evaluate` with its run ID. Run `cross_validation`, `validation_curves`, `tune`, `learning_curves`, `time_learning_curves`, `feature_selection` and `adversarial_validation`. Return the run IDs, selected settings and metrics. Show which curve rows received test scores. Report the population diagnostic separately.

| Task | What to look for | Managed table |
|---|---|---|
| `train` | One fitted pipeline and a reusable model URI | `predictions` |
| `evaluate` | Replay the saved training plan and check its score | `segments` |
| `cross_validation` | Two independent forward folds | `folds` |
| `validation_curves` | Compare three values of `C` | `curve` |
| `tune` | Run three Optuna grid trials | `trials` |
| `learning_curves` | Try 75% and 100% of each training fold. Test the preset 100% | `curve` |
| `time_learning_curves` | Fit on the last two days of each training fold | `curve` |
| `feature_selection` | Compare both features with the remaining feature after elimination | `selection` |
| `adversarial_validation` | Predict data origin, reported as ROC AUC. Inspect feature drift | `diagnostics`, `drift` |

The following commands perform the walkthrough on the local copy. Each preview and run shares the same arguments. The JSON files in `$results` preserve the plans and summaries. Validation reserves no runs. The leaderboard opt-out keeps this demonstration outside the competition budget.

```sh
results="$(mktemp -d)"
(
  set -eu
  run_example_task() {
    task=$1
    shift
    set -- example.search --task "$task" --request-id "demo-$task" \
      --agent walkthrough --experiment-id walkthrough-01 \
      --hypothesis "How does the baseline behave across tasks?" --no-leaderboard --json "$@"
    ml validate "$@" --show-resolved > "$results/$task-plan.json"
    ml run "$@" > "$results/$task.json"
    python -c 'import json, sys
r = json.load(sys.stdin)
print(r["task"], r["run_id"], r["metrics"])' < "$results/$task.json"
  }

  run_example_task train
  train_id=$(python -c 'import json, sys; print(json.load(sys.stdin)["run_id"])' < "$results/train.json")
  run_example_task evaluate --source-run-id "$train_id"
  for task in cross_validation validation_curves tune learning_curves \
              time_learning_curves feature_selection adversarial_validation
  do
    run_example_task "$task"
  done
)
```

Inspect the six fold rows. Only the two selected rows should have test scores.

```sh
curve_id=$(python -c 'import json, sys; print(json.load(sys.stdin)["run_id"])' < "$results/validation_curves.json")
ml table "$curve_id" curve --json
ml table "$curve_id" folds --json
```

## Managed Python

Start Python in the shell where you set `ML_PROJECT`. You can run this example on its own or after the CLI loop finishes. Matching request IDs retrieve completed results. A request that is still running raises `RunInProgress`. Use fresh request IDs if you change the recipe.

```python
import machine_learning_lib as ml

def run_task(task, **options):
    return ml.run(
        "example.search",
        task=task,
        agent="walkthrough",
        experiment_id="walkthrough-01",
        hypothesis="How does the baseline behave across tasks?",
        request_id=f"demo-{task}",
        log_to_leaderboard=False,
        **options,
    )

trained = run_task("train")
replay = run_task("evaluate", source_run_id=trained.run_id)
assert replay.metrics == trained.metrics
print(trained.model_uri, trained.table("predictions"))

cv = run_task("cross_validation")
print(cv.table("folds"))

for task, table in [
    ("validation_curves", "curve"),
    ("tune", "trials"),
    ("learning_curves", "curve"),
    ("time_learning_curves", "curve"),
    ("feature_selection", "selection"),
    ("adversarial_validation", "drift"),
]:
    result = run_task(task)
    print(task, result.run_id, result.metrics)
    print(result.table(table))
```

The managed tasks share the same folds for comparable candidates. Tuning, feature selection and validation curves select on validation. Learning curves use the training size specified by `report_at`, even when a different size has lower validation error. Only `train` publishes a reusable model. To keep a tuned model, put the chosen settings into a separate recipe and run `train` with a new request ID.
