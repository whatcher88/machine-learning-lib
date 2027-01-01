# Component contracts

Proposed API for implementers of [the shared ML library](design.md). Start with the smallest interface that owns a behavior. A project supplies its classes and functions through [decorators and explicit category imports](design.md#registering-a-project-and-its-components). Project components receive typed data and context. The library owns resource selection, result storage, tracking and leaderboard publication.

## What crosses a component boundary

| Object | Required content | Invariant |
|---|---|---|
| `Batch` | Unique row keys, ordered feature frame, optional target, optional sample weights, context | All arrays have identical keys and order. A sampled batch retains source IDs or identifies synthetic rows |
| `FeatureSchema` | Ordered input names, logical types, generated names, original column mapping, categorical vocabularies | Derived from fit rows and frozen on transform |
| `FitContext` | Seed, schema, problem, classification metadata when applicable, optional inner stopping batch, requested diagnostics | No shared test labels or future outcome columns |
| `Predictions` | Row keys plus declared fields such as `score`, `probability`, `label`, `value` and named intermediate outputs | Exactly one output row per input row. Preserve raw and corrected values separately |
| `FitResult` | Fitted pipeline, sampling and optional tables, selected iteration and duration | Direct fits own separate state. The mapping interface preserves configured trainer diagnostics |
| `EvaluationReport` | Keyed predictions and a `Report` with metrics and optional segments | One prediction pass supplies the overall population and every slice |
| `Report` | Scalar map, named tables, counts and undefined reasons | Metric names, inputs, units and directions match declarations |
| [`Headline`](experiments.md#shared-summary) | Test metric, value, direction, selected point, aggregation, fit count, sample deviation and optional comparison key | One score per selected point. A local score alone grants no leaderboard eligibility |
| `TaskResult` | Scalar map, tables, diagnostics, selected point, optional headline and optional fitted pipeline | Carries data in memory. Only `train` publishes a reusable pipeline |
| `RunResult` | Identifiers, status, metrics, optional headline, artifact descriptors, optional model URI and table accessor | Preserves the selected point and full score precision across the worker, DuckDB and JSON CLI |

The package exports the author-facing base classes at `machine_learning_lib`. Heavy integrations live in optional modules. A disposable project registry is assembled from the selected project's configuration. Importing the core must work without Torch, AWS credentials, W&B or any consumer package.

## Project registry

A decorator attaches an immutable declaration to the original class or function and returns it unchanged. Its arguments supply the public name and any kind-specific options. It never writes to a global registry. A project handle collects declarations from the public objects imported in each category’s `__init__.py`. Python can cache those imports across handles because each handle builds its own lookup table.

| Category under `components.package` | Decorator | Export |
|---|---|---|
| `sources` | `@register.source("daily_sales")` | Dataset source or reader |
| `splitters` | `@register.splitter("branch_holdout")` | Splitter |
| `samplers` | `@register.sampler("seasonal")` | Fit-only sampler |
| `preprocessors` | `@register.preprocessor("stock_encoder")` | Feature transformer |
| `estimators` | `@register.estimator("sales_net")` | Estimator or network adapter |
| `calibrators` | `@register.calibrator("sale_probability")` | Probability calibrator |
| `postprocessors` | `@register.postprocessor("unit_bias")` | Fixed or learned output transform |
| `metrics` | `@register.metric("units_mae", input="value", direction="min")` | Scalar function. Without `direction` it is only shown, and cannot be the objective or a tie-break |
| `evaluators` | `@register.evaluator("forecast_metrics")` | Evaluator returning a report. A score with the direction `None` is only shown |
| `trainers` | `@register.trainer("weighted_fit")` | One fit policy |
| `tasks` | `@register.task("backtest")` | Task with an output contract |

**Collection rules**

1. Resolve the trusted package from the selected `mlproject.yaml`. Templates select short names only. Import the required categories by their fixed names. An absent optional category contributes no declarations. A broken import inside an existing category fails with the original dependency error and category path.
2. Inspect public class and function bindings in the category namespace. Ignore module objects, private names and undecorated helpers. Read only the object's own declaration so subclasses never inherit a registration. Validate kind, required base class or callable signature, options and supported inputs before publishing the category.
3. Index by kind and declared name. Reject collisions with built-ins and other implementations. Metrics and evaluators share the `evaluation.metrics` lookup, so reject ambiguous names across those two categories too. Show both Python paths in errors. An unknown name should suggest the expected import file. Two built-in metrics give way: when a project has its own metric or evaluator named `bias` or `wape`, its configs use that one, and a leaderboard with a `metrics` block that lists the name is refused: rename the project's own, or list another metric.
4. Keep the validated catalog on the project handle. Resolve fresh instances for each fit. Record selected objects by kind, name, module, qualified symbol and package digest. On reload verify the required prediction components against that manifest. Avoid importing training-only categories during inference.

Loading a category executes its public imports together. Keep network construction and heavy optional imports inside adapter methods. Importing `machine_learning_lib.pipeline.estimators.torch.TorchEstimator` works without PyTorch. Validate that dependency when a Torch estimator is selected. A project exposing two implementations under different Python identifiers must still give each a unique registered name.

## Pipeline components

The [prediction stages](design.md#what-belongs-in-the-pipeline) live under `machine_learning_lib.pipeline`. Use [direct composition](python.md) to fit instances in memory. Local components can implement the same contracts without a decorator or project. Use the project handle for managed recipes so the same registry resolves project and built-in implementations during construction and reload.

```python
from machine_learning_lib.config import open_project
from machine_learning_lib.data import load_dataset
from machine_learning_lib.training import Trainer

project = open_project("tests/fixtures/example")
request = project.resolve("example.regression")
dataset = load_dataset(request.dataset)
model = project.build_pipeline(request)
trainer = Trainer(request.trainer, registry=project.registry)
fit = trainer.fit(model, train_data=dataset.training_data().train)
test = dataset.scoring_data("test")
predictions = fit.pipeline.predict(test.X, context=test.inference_context)
```

The example assumes the fixture package is importable. Project authors export implementations from category packages such as `example_ml.preprocessors`. Import their base classes from `machine_learning_lib`. For low-level tests, `machine_learning_lib.pipeline.build_pipeline` and `machine_learning_lib.pipeline.load_pipeline` also accept a registry directly. The root `machine_learning_lib.load_pipeline(path, trusted_sha256=...)` reads a [standalone archive](python.md#save-and-reload-a-standalone-file).

**Column transforms.** A `Preprocessor` fits on a feature frame and aligned labels. It returns a keyed frame with identical row order from `transform`. Override `source_columns(inputs)` when generating names. Return a mapping in output order from each generated name to its immediate source. The pipeline composes those mappings back to raw inputs. Override `vocabularies()` for learned categories. The built-in one-hot encoder preserves missing values with an indicator. Unseen values produce all zeros by default or fail with `handle_unknown: error`. Numeric widths are compatible. A change between string, numeric and boolean logical types fails. Native categorical adapters receive training levels, with unseen categories represented as missing.

**State and context.** A `Preprocessor`, `Calibrator` or `LearnedPostprocessor` stores JSON-compatible fitted values in `self.state` or overrides `save(writer)` and `restore(reader)` together. Each instance receives an independent path. Increment its serializer version when the representation changes. Declare `context_fields` on a postprocessor. Override `bind_output(schema)` to bind class labels or units when the pipeline fits or reloads, as in [Threshold](../src/machine_learning_lib/pipeline/postprocessors/threshold.py). For learned correction, set `observed_field` to read an observed value from correction context during fitting. By default the fit target is the correction batch label. The estimator receives features alone at prediction time.

**Saving.** Call `model.save(writer)` and pass `**archive_metadata(model)` from `machine_learning_lib.pipeline` to `ArchiveWriter.finish` alongside the retained wheel, component package and runtime lock. Restore through `project.load_pipeline(verified_archive)`. Built-in linear and logistic adapters retain their JSON codecs. The default project sklearn codec requires a trusted, verified archive before loading joblib bytes.

## Estimator

The following is an interface sketch. An estimator owns one model fit, its predictions and any diagnostics it can compute. It receives transformed features and aligned targets. The trainer orchestrates the surrounding preprocessing, row selection, calibration and correction.

```python
from abc import ABC, abstractmethod
from typing import ClassVar, Self

from machine_learning_lib.types import (
    Batch, Capabilities, FeatureImportance, FitContext,
    ModelReader, ModelWriter, Predictions, TrainingHistory,
)

class Estimator(ABC):
    capabilities: ClassVar[Capabilities]

    @abstractmethod
    def fit(self, batch: Batch, *, context: FitContext) -> Self:
        """Fit this fresh instance and return it."""

    @abstractmethod
    def predict(self, batch: Batch) -> Predictions:
        """Return keyed outputs in the declared scale and class order."""

    def training_history(self) -> TrainingHistory | None:
        return None

    def feature_importance(self) -> FeatureImportance | None:
        return None

    @abstractmethod
    def save(self, writer: ModelWriter) -> None:
        """Serialize fitted state using the declared format."""

    @classmethod
    @abstractmethod
    def load(cls, reader: ModelReader) -> Self:
        """Restore exactly the saved parameters and fitted state."""
```

Constructor arguments describe the recipe and must have declared types, defaults and constraints. Instantiate from validated parameters for each fold or trial. The registry holds declarations and their classes or callables. Never reuse a fitted instance between folds. An adapter may use the native library’s clone protocol when it preserves this behavior.

**Predictions.** Binary output contains one probability per row for the named positive class. Multiclass output preserves the class axis. Regression output includes units and target scale. A score-only model declares that capability. Validate requested fields before training. The public pipeline returns keyed `Predictions` from `predict`. Classification pipelines expose `predict_proba` for the probability output. The underlying estimator implements a single prediction contract.

**Capabilities.** Each estimator declares supported problems, prediction fields, sample weights, categorical inputs, stopping support, training history, native importance and serializer version. Reject requests that change fitting semantics when unsupported, such as ignoring weights. A missing optional diagnostic is recorded as unavailable with a reason. A promised diagnostic that fails records a warning and preserves a usable model.

**Feature importance.** An implementation reporting native importance returns rows containing transformed feature, source feature, method, scale and numeric value. Preserve signed contributions and distinguish gain, coefficients and permutation scores. The output writer sorts using the declared method and applies `top_k`. For cross-validation, store per-fold values and report coverage. A missing feature is absent, never an implicit zero. Permutation importance is an explicit evaluation operation with a named validation batch, scorer, seed and repeat count. It is never a hidden fallback that incurs extra predictions.

**Training history.** Each fit can emit step, split, metric and value. The task attaches point and fold identifiers. A single-step model may have no history. The final evaluator’s test score belongs in `metrics`. Keep step logs in a separate namespace so the last epoch cannot overwrite the decision score.

## Adapters and neural networks

The base class is for implementing a new model family. Adapters implement the methods common to a family, including persistence and prediction normalization. A new sklearn-compatible estimator can use the `SklearnEstimator` adapter with a constructor for an unfitted native model. The adapter forwards only declared fit options and takes the positive column using `classes_`.

```python
# src/pcfactory_ml/estimators/forest.py
from machine_learning_lib import register
from machine_learning_lib.pipeline.estimators.sklearn import SklearnEstimator

@register.estimator("forest")
class SalesForest(SklearnEstimator):
    problem = "binary"
    supports_sample_weight = True
    importance_method = "impurity_decrease"

    def __init__(self, trees: int = 200):
        super().__init__()
        self.trees = trees

    def build_estimator(self, context):
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(n_estimators=self.trees, random_state=context.seed)
```

Only the adapter author imports the native dependency. With `importance_method` set, the adapter maps `feature_importances_` to named features and checks the vector length. An estimator with custom importance semantics can override `feature_importance()`.

Export both implementations from the same category. A template selects `forest` or `sales_net` by its decorator name.

```python
# src/pcfactory_ml/estimators/__init__.py
from .forest import SalesForest
from .sales_net import SalesNet
```

The built-in `tabular_mlp`, `ft_transformer` and project [SalesNet](design.md#neural-networks) specialize `TorchEstimator`. The adapters declare their parameters and build a network. The networks compose layers from [torch/modules](../src/machine_learning_lib/pipeline/estimators/torch/modules/__init__.py). Import the network or its layers inside `build_network` to keep discovery independent of Torch.

Built-in estimator packages live under [pipeline/estimators](../src/machine_learning_lib/pipeline/estimators/__init__.py). Each family exports its registered classes. A project extending Torch declares `machine-learning-lib[torch]` in the consumer wheel dependencies and uses `@register.estimator("sales_net", dependency="torch")`. See the [packaged example](../tests/models/network_ml/estimators/sales_net.py) and [model guide](models.md).

| Owner | Contract |
|---|---|
| Network class | Validate architecture parameters, implement `build_network(schema)`, declare logits or probability output |
| Torch adapter | Convert the feature frame using the fitted schema, build batches, bind loss and optimizer from the trainer policy, train and restore the best checkpoint |
| Trainer | Supply stopping rows, seed, device and policy. Ensure fit, calibration and correction inputs are disjoint |
| Prediction and serialization | Apply the output link once, persist architecture and weights, restore using the registered class and frozen schema |

A hidden width sweep creates new instances of one registered class. A different forward pass gets its own decorated class and category import. Native importance is optional for neural networks. Test the MLP on a CPU with a batch of one, an unknown category and a saved checkpoint reloaded in a fresh process.

### Classifier and regressor selection

Use the estimator name for an explicit implementation. An optional `family` in `@register.estimator` adds a shortcut. For example, the [CatBoost classifier](../src/machine_learning_lib/pipeline/estimators/catboost/classifier.py) supports binary and multiclass targets. Its [regressor](../src/machine_learning_lib/pipeline/estimators/catboost/regressor.py) supports regression. Both declare `family="catboost"`. The catalog rejects overlapping problem sets and collisions with a concrete name.

The resolved plan records the selected class and name. For problem-specific parameter checks, implement the class method `validate_parameters(problem, parameters)`. It runs during recipe resolution, before training or native model creation. The model codec checks the saved layout during reload.

## Other extension points

| Base class or callable | Author implements | Library verifies |
|---|---|---|
| `DatasetSource` | `read(spec)` returns a snapshot with the requested columns and keys | Source identity, types, availability and nonempty required partitions |
| `Splitter` | `split(rows, spec)` returns fit and validation keys within the supplied pool | Disjoint keys, group restrictions, time boundaries and label maturity |
| `Sampler` | `sample(batch, seed)` returns an aligned batch with row lineage | Training-only scope, reproducibility and weight compatibility |
| `Preprocessor` | `fit(X, y)`, `transform(X)`, output schema and fitted state | Key preservation, generated names, unseen values and fold isolation |
| `Calibrator` | `fit(scores, y)` and `transform(scores)` | Held-out input, probability bounds, target class and group fallback |
| `Postprocessor` | `transform(predictions, context)` returns enriched predictions | Required fields, key order, units and absence of outcomes at inference |
| `LearnedPostprocessor` | Additionally `fit(predictions, observed, context)` and state persistence | Independent correction rows, frozen upstream version and deterministic replay |
| `Metric` or decorated function | `(actual, predicted) -> float` plus direction, unit and input | Aligned target and prediction types. Require explicit support for weighting |
| `Evaluator` | `evaluate(batch, predictions) -> Report` plus required fields and named scores | Unique output names, units, segment coverage and missing values |
| `Trainer` | `fit(pipeline, train, *, calibration=None, correction=None, stopping=None)` | One fitted pipeline plus diagnostics, no evaluation side effects |
| `Task` | `run(ctx) -> TaskResult` plus declared options and output schema | Split access, result validation, one publication and artifact policy |

The `Evaluator` extension keeps its original signature. Pass instances to [`PipelineEvaluator`](python.md#use-a-local-component) to score a fitted predictor on a batch. A direct trainer fits a private copy of the recipe. A configured trainer receives a fresh pipeline from the task and fits it in place.

To customize fitting, export a `@register.trainer("weighted_fit")` class from the project's `trainers` package. Select it with `trainer.name: weighted_fit` in addition to the usual seed and strategy. It receives the resolved `TrainerSpec` plus `registry` and `diagnostics` keyword arguments. Subclass [Trainer](../src/machine_learning_lib/training/trainer.py) to retain the shared fitting order. Use `fit(self, pipeline, train_data, *, stopping_data=None, calibration_data=None, correction_data=None)`. Registered trainers using the original batch names remain supported. Return the `FitResult` from `super().fit(...)` to use a fresh copy or `super().fit_in_place(...)` to fit the supplied pipeline. The managed task binds the returned predictor for scoring. Older project trainers returning a diagnostics mapping must fit the supplied pipeline in place. Omitting the name selects the built-in trainer. [Task tests](../tests/score/test_train.py) check that frozen evaluation never constructs a trainer.

A plan records every constructor setting with its default, and leaderboards compare plans. When you add a setting to a component that is already in use, also list it in the class attribute `later_parameters`. It then stays out of the plan until someone sets it, and existing leaderboards keep accepting runs.

Custom stateful components follow the same reader/writer contract as the estimator, either directly or through an adapter. Store fitted parameters, class identity, format version and required runtime dependencies. Do not serialize an open connection, tracker, training dataset or temporary path. On reload, resolve project functions and classes from the [bundled consumer wheel](design.md#serving-a-model-with-custom-components) installed in the prepared runtime. Record the Python import path separately from the wheel distribution name, version and SHA-256. Require both the recorded implementation and the matching fitted state. A short name or version alone cannot identify the training code.

The model writer includes the entire training wheel once for a project with `components.package`. Component authors declare required inference assets and dependencies. Keep module imports independent of training-only packages, local repository paths and live services.

The same component implementation supports [both loading modes](design.md#serving-a-model-with-custom-components). With `isolated=True`, only the worker imports project prediction code and restores fitted objects. Return keyed predictions using the public data types so the caller can consume them without installing the project wheel. Test the same batch in a prepared process and through the worker with the source checkout unavailable. Compare schema, row order, named outputs and values within the adapter’s tolerance.

### Forecast correction example

The postprocessor receives the raw unit forecasts emitted by `forecast`. This sketch illustrates the global correction arithmetic. The project’s grouped version applies the same calculation to supported groups and stores a global fallback. A missing outcome is excluded before fitting by the maturity check.

```python
import numpy as np

def fit_unit_factor(observed, predicted):
    actual = np.asarray(observed, dtype=float)
    forecast = np.asarray(predicted, dtype=float)
    if actual.ndim != 1 or actual.shape != forecast.shape or not actual.size:
        raise ValueError("Expected aligned, nonempty unit vectors")
    if not np.isfinite(actual).all() or not np.isfinite(forecast).all():
        raise ValueError("Expected finite units")
    if (actual < 0).any() or (forecast < 0).any():
        raise ValueError("This policy requires nonnegative unit counts")
    total = forecast.sum()
    return float(actual.sum() / total) if total > 0 else 1.0
```

Store the factor together with the correction cutoff, group key, input and output units, sample size, support policy and upstream model digests. Retain unadjusted units for diagnostics. The correction creates no new forecast rows. Reject a mismatched upstream model digest. A new model requires a newly fitted correction or an explicitly uncorrected pipeline. Compare corrected and raw forecasts on the same future rows.

## Tasks and results

`TaskContext` is the narrow bridge between task code and shared services. It owns the resolved options and exposes partition access, a fresh pipeline builder, a trainer, evaluation and diagnostics. Tasks return data. Persistence is centralized. A custom task declares one result schema and whether it can produce a compatible leaderboard score. A result table cannot be named `segment_scores`: the results database keeps the scores by segment under that name.

| Operation | Required invariant |
|---|---|
| Train | One fitted pipeline. After reload, the same keys and features reproduce the same ordered predictions within the adapter tolerance |
| Evaluate | Frozen model or stored predictions. No fitting. Preserve the parent run ID and every input digest |
| CV | One fresh instance per fold. Each model scores the exact same filtered test keys. Preserve validation scores separately |
| CV experiments | Select by validation or use the learning curve’s preset `report_at`. Score only the selected candidate on test. Retain diagnostics according to scope |
| Diagnostic | Label the result diagnostic and omit a competitive rank |

See the [output matrix](design.md#the-task-result-contract) for table names, storage and optional diagnostics. A new component is ready when a consumer can discover it by name, exercise it through a real task, inspect supported outputs and reproduce predictions after a clean reload.

### How the task loops fit together

The [example validation curve](../tests/fixtures/example/templates/example.search.yaml) tries three values of `C` on two folds. Each value is one candidate, identified by `point_id` in the result tables.

1. [`ValidationCurvesTask`](../src/machine_learning_lib/tasks/experiments/validation_curves.py) calls [`ExperimentRunner.run_candidate()`](../src/machine_learning_lib/tasks/experiments/search.py) once per value.
2. [`fit_cross_validation()`](../src/machine_learning_lib/tasks/cross_validation.py) loops over the folds. Each fold calls the same [`ctx.fit()`](../src/machine_learning_lib/tasks/context.py) as [`TrainTask`](../src/machine_learning_lib/tasks/train.py), then predicts and scores its validation rows. The resulting `CrossValidationResult` holds the candidate’s fitted models and validation scores.
3. After all six fits, `runner.evaluate_selected_candidate()` calls `evaluate_folds_on_test()` once. It reuses both models from the candidate with the lowest mean validation error and averages their scores on the same test rows.

Plain cross-validation runs steps 2 and 3 for one candidate directly. [Tuning](../src/machine_learning_lib/tasks/experiments/tune.py) runs the outer loop over Optuna trials. [Learning curves](../src/machine_learning_lib/tasks/experiments/learning_curves.py) vary the training rows within each fold and fix the test candidate with `report_at` before fitting.
