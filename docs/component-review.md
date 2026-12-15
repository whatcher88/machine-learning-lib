# Shared component review

This review compares Fortify `f537486` and PC Factory `56528ae` with the local library before Milestone 3. The source locations in the tables are relative to `fortify_machine_learning/model/` and `src/machine_learning/model/` respectively, unless a project path is specified. Both repositories remain independent of this package.

## What the library now shares

| Source in both projects | Decision | Check |
|---|---|---|
| `estimators/{catboost,lightgbm,xgboost}/{classifier,regressor}.py` | Use separate classifier and regressor classes. Share the native dataset, fit and serialization logic within each family. Keep the configured problem and concrete class visible in the resolved plan. | [Resolution](../tests/project/test_estimator_selection.py), [native objectives and weighted stopping](../tests/models/test_parity.py) |
| `preprocessors/imputers.py` and `preprocessors/categorical.py` | Provide typed constant imputation, rare string grouping and optional integer codes as independent steps. Learn only the vocabulary observed in the training fold. PC's strict count greater than five corresponds to `min_count: 6`. | [Missing, rare and unseen values](../tests/fit/test_shared_transforms.py) |
| `estimators/pytorch/modules/{activations,embedding,standard,residual}.py` | Both projects contain identical Python sources. Adapt the reusable patterns as [Torch layers](../src/machine_learning_lib/pipeline/estimators/torch/modules/__init__.py). Use distinct missing and unseen tokens, a projection on width changes and a prediction head sized for the problem. | [Layer tests](../tests/models/test_torch_modules.py) |
| `estimators/pytorch/simple_mlp.py` and `more_complex_mlp.py` | Compose a [tabular MLP](../src/machine_learning_lib/pipeline/estimators/torch/networks/mlp.py) from a fitted vocabulary and a configurable dense head. Keep the original library MLP weight keys. Convert logits once. A project can declare a network that already produces probabilities. | [Input order, checkpoints and class semantics](../tests/models/test_torch.py) |
| `estimators/pytorch/transformers.py` and `modules/transformer.py` | The [FT-Transformer](../src/machine_learning_lib/pipeline/estimators/torch/networks/ft_transformer.py) combines trainable numeric and categorical tokens, attention across features and a direct path from raw numeric columns. Use PyTorch multi-head attention. | [Saved-model tests](../tests/api/test_model_reports.py) |
| `calibrations/platt.py` | Retain the library's independent calibration period and explicit group support policy. Keep observed outcomes outside prediction inputs. | [Grouped calibration](../tests/calibration/test_platt.py) |

Fortify's `projects/claropay/templates/catboost.baseline.yaml` and `xgboost.baseline.yaml` illustrate the distinction between preserving strings for categorical splits and encoding them as integers. The three PC Factory recipes in `projects/machine_learning_models/` use frequency cutoffs. The library exposes those decisions through [column groups](models.md#prepare-mixed-features).

The project trainer hook was discoverable but the local task always constructed the built-in trainer. [Trainer selection](../tests/score/test_train.py) now resolves a declared project trainer, passes the full policy and constructs it only for a fit. The default trainer continues to use declared row weights without deriving class priors.

## Direct Python composition and managed experiments

For Milestone 2.5 we compared the same two checkouts read-only. The paths below start at `fortify_machine_learning/` and `src/machine_learning/`. The [visits parity checks](../tests/api/test_native_parity.py) cover a CLI experiment and a direct fit. The [object tests](../tests/api/test_native.py) exercise the differences.

| Consumer evidence | Shared behavior | Library choice |
|---|---|---|
| Both `model/pipeline.py` constructors accept an estimator and preprocessing groups or a configuration | Ordered column steps precede a concrete estimator | `ColumnGroup` stores step instances. The problem defines target and output semantics. One `Pipeline` passes ungrouped declared features through and retains source names. |
| Both `trainer.py` implementations fit the preprocessor, transform validation, sample estimator data and return a model and metrics | An independent trainer controls one fit and returns diagnostics | Preserve source IDs through sampling. Keep separate stopping, calibration and correction batches. Score validation outside the trainer. Each direct fit copies the recipe, while a task supplies a fresh model to its configured trainer. |
| Fortify `evaluation/evaluator.py` and `evaluation/segments.py`, PC Factory `task/evaluate.py` | Report probability metrics and thresholded decisions on a split | Bind fields to the fitted schema instead of inspecting estimator name suffixes. A fixed decision cutoff travels with the model. The weighted report operating point is separate and shared by slices. Preserve full precision and sparse-group reasons. |
| Fortify `tasks/train.py` and PC Factory `task/train.py` | The managed task owns orchestration and model publication | Agents work through project YAML and JSON commands. A direct fit writes nothing automatically. Explicit standalone saves require built-in stages and an external digest to reload. Project code travels in a retained wheel. |

## Differences to preserve in migration tests

| Topic | Evidence and decision |
|---|---|
| Weighting | Fortify's `fortify_machine_learning/trainer.py` and `dataset/weighting.py` distinguish per-class cost normalization from the prior after sampling. Its LightGBM classifier can score stopping rows without the validation weights used by the other boosters. Preserve each recipe's choice explicitly when translating it. |
| Loss and stopping | PC Factory's `projects/machine_learning_models/regressor/configs/regressor.yaml` requests MAE for both loss and evaluation. The library's `eval_metric: mae` changes the stopping criterion. It leaves the regression training objective unchanged. A migration must check both settings. |
| Columns | The two legacy `pipeline.py` builders attach group types and prefixes and can drop unused columns. The library passes through ungrouped declared features. Compare generated names, order, dtypes and integer-valued category semantics on a keyed fixture. |
| Binary thresholds | For labels `[0, 1, 0]`, probabilities `[0.9, 0.7, 0.2]` and weights `[2, 1, 98]`, 0% and 2% FPR are equally close to 1%. Fortify's `evaluation/metrics/binary.py` takes the first nearest rate and achieves zero recall. The [library policy](../src/machine_learning_lib/evaluation/_operating_point.py) favors higher recall and achieves 1 at threshold 0.7. Version any change to the scoring rule before comparing runs. |
| Network state | The old networks refer to an earlier package path and some apply sigmoid in the model. The new networks use fitted schemas, different tensor inputs and a shared output contract. Porting their design does not establish compatibility with their trained weights. |

## Reviewed candidates for future work

- **Reusable estimators and transforms.** Both repositories have KNN classifiers and regressors, robust scaling, quantile clipping and additional calibration methods. Add each with a named implementation, representative input and saved-state check when selected for the catalog. A KNN adapter should report native importance as unavailable.
- **Fold-dependent features.** Target encoding and weight of evidence need out-of-fold training values. Review the consumer cross-validation executors and registered splitters with Milestone 3. Preserve the shared test population and prevent any transform from learning on its own validation rows.
- **Multi-column transformations.** PCA and interactions need lineage from several source features. The current importance schema maps each generated feature to one source. Extend that contract before using those transforms in a ranked experiment.
- **Consumer policies.** Keep Fortify routing, marketing maps and score bands, and PC Factory's forecast funnel and budget allocation in the respective projects. The shared stages provide the extension points. Clustering, anomaly detection and survival need their own target and prediction contracts before becoming library problems.

## Review before merging

For a new component, record the comparable source in each project, the shared behavior, the deliberate differences and the test that proves the behavior. Check the actual exported class, the resolved plan, the fitted output and a saved model. Run the [package layout checks](../tests/contracts/test_package_layout.py) and the [offline suites](../tests/README.md). Use the [implementation plan](implementation.md) for milestone scope.

## Cross-validation

Fortify’s `fortify_machine_learning/tasks/cross_validation.py` and PC Factory’s `src/machine_learning/task/cross_validation.py` build independent models on the training pool and reuse a shared test set. Both are useful references for which objects a fold owns. The [local executor](../src/machine_learning_lib/tasks/cross_validation.py) creates a fresh project pipeline and trainer for each fold using the same registered components as `train`.

The YAML splitter controls assignment explicitly. The [planner](../src/machine_learning_lib/data/folds.py) retains row IDs, reserves stopping, calibration and correction inside each fold, and records missing history as a failure. The outer validation rows and test batch stay outside trainer calls. Every planned objective and tie-break must be finite. The separate validation and scoring passes let a future search discard losing candidates without evaluating them on test.
