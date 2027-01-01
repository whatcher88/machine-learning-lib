"""Project-bound training and evaluation services."""

from dataclasses import replace
from functools import cached_property

import pandas as pd

from ..contracts.tasks import trainer_batches
from ..evaluation.entry import score_entry
from ..evaluation.pipeline import check_labels, score_predictions
from ..pipeline import Pipeline
from ..training import FitResult, Trainer
from ..types import Diagnostics, TrainingData


class LocalTaskContext:
    def __init__(
        self,
        project,
        request,
        dataset,
        *,
        predictor=None,
        observe_test=None,
        frozen_scoring=None,
        required_diagnostics=frozenset(),
    ):
        self.project = project
        self.request = request
        self.options = request.options
        self._dataset = dataset
        self._pipeline = None
        self.predictor = predictor
        self._observe_test = observe_test
        self._frozen_scoring = frozen_scoring or {}
        self._required_diagnostics = required_diagnostics

    @cached_property
    def trainer(self):
        if self.predictor is not None:
            raise RuntimeError("Frozen evaluation cannot construct a trainer")
        diagnostics = self._required_diagnostics | frozenset(
            key
            for key in ("training_history", "feature_importance")
            if self.options.outputs.get(key)
        )
        policy = self.request.trainer
        registry = self.project.registry
        cls = registry.lookup("trainer", policy.name).symbol if policy.name else Trainer
        return cls(policy, registry=registry, diagnostics=diagnostics)

    def training_data(self):
        if self.predictor is not None:
            raise RuntimeError("Frozen evaluation cannot access training data")
        return self._dataset.training_data()

    def diagnostic_features(self):
        """Only the distribution diagnostic may compare populations without a fitted model."""
        if self.request.task != "adversarial_validation" or self.predictor is not None:
            raise RuntimeError("Population features require a distribution diagnostic")
        data = self.training_data()
        batches = (data.train, data.stopping, data.calibration, data.correction, data.validation)
        train = pd.concat(
            [batch.X for batch in batches if batch is not None], verify_integrity=True
        )
        return train, self._dataset.scoring_data("test").X

    def for_point(self, request, *, required_diagnostics=frozenset()):
        """Bind an independent candidate to the same frozen folds and test batch."""
        if self.predictor is not None:
            raise RuntimeError("Frozen evaluation cannot fit another model")
        return LocalTaskContext(
            self.project,
            request,
            self._dataset,
            required_diagnostics=required_diagnostics,
            observe_test=self._observe_test,
        )

    def fold_contexts(self):
        """Each fit gets a fresh trainer and model, with only its own training batches."""
        if self.predictor is not None:
            raise RuntimeError("Frozen evaluation cannot fit folds")
        for data in self._dataset.folds:
            yield (
                self.for_point(self.request, required_diagnostics=self._required_diagnostics),
                data,
            )

    def new_pipeline(self):
        if self.predictor is not None:
            raise RuntimeError("Frozen evaluation cannot fit another model")
        self._pipeline = self.project.build_pipeline(self.request)
        return self._pipeline

    def fit(self, data: TrainingData) -> tuple[Pipeline, Diagnostics]:
        """Fit a new task-owned pipeline and bind that exact predictor for scoring."""
        model = self.new_pipeline()
        # Project trainers may implement the original fit -> diagnostics protocol.
        # The built-in trainer owns a fresh model, so it needs no second copy.
        if self.request.trainer.name:
            fit = self.trainer.fit
            batches = trainer_batches(
                fit,
                stopping=data.stopping,
                calibration=data.calibration,
                correction=data.correction,
            )
            result = fit(model, data.train, **batches)
        else:
            result = self.trainer.fit_in_place(
                model,
                train_data=data.train,
                stopping_data=data.stopping,
                calibration_data=data.calibration,
                correction_data=data.correction,
            )
        fitted = result.pipeline if isinstance(result, FitResult) else model
        if fitted.output_schema is None:
            raise ValueError("A trainer must return a fitted pipeline or fit the supplied pipeline")
        self._pipeline = fitted
        return fitted, result

    def scoring_data(self, split):
        if split != self.options.score_on:
            raise ValueError(f"Only {self.options.score_on} scoring was requested")
        if (
            split == "test"
            and self.predictor is None
            and (self._pipeline is None or self._pipeline.output_schema is None)
        ):
            raise RuntimeError("Cannot request test rows before fitting the selected model")
        batch = self._dataset.scoring_data(split)
        if split == "test" and self._observe_test is not None:
            self._observe_test(batch)
        return batch

    def _board_batch(self, batch):
        """Return the rows of the leaderboard if the batch has their keys, in any order.

        A task can evaluate a changed copy of its scoring batch. The answer and the rows that
        count still come from the leaderboard. Other rows, such as those of a fold, give None.
        """
        if self.request.board is None:
            return None
        scored = self._dataset.scoring_data(self.options.score_on)
        same = len(batch.keys) == len(scored.keys)
        same = same and (scored.keys.get_indexer(batch.keys) >= 0).all()
        return scored if same else None

    def _score_on_board(self, schema, batch, predictions, include_segments):
        """Score the rows of the leaderboard, which on_board put in the scoring batch."""
        board = self.request.board
        # A project's own trainer can choose the class, so the check of the config is not enough.
        if schema.positive_class not in (None, 1):
            raise ValueError(
                f"The leaderboard {board.name} measures the positive class 1. "
                f"This model answers for {schema.positive_class!r}"
            )
        check_labels(schema, batch)
        # on_board has warned when it could not read the columns of the segments.
        skipped = batch.context is not None and batch.context.attrs.get("segments_skipped")
        if skipped or not include_segments:
            board = replace(board, segments=())
        rows = batch.y.to_frame(board.label)
        if batch.context is not None:
            rows = batch.context.assign(**{board.label: batch.y})
            # pandas can drop them, and where is bound to the types of the file.
            rows.attrs["types"] = batch.context.attrs["types"]
        return score_entry(
            board,
            rows,
            predictions,
            registry=self.project.registry,
            positive_class=schema.positive_class,
            **self._frozen_scoring,
        )

    def evaluate(self, batch, predictions, *, include_segments=True):
        schema = (self.predictor or self._pipeline).output_schema
        if (scored := self._board_batch(batch)) is not None:
            report = self._score_on_board(schema, scored, predictions, include_segments)
        else:
            # Without a leaderboard of blocks, or on other rows such as those of a fold.
            report = score_predictions(
                schema,
                batch,
                predictions,
                self.request.evaluation,
                registry=self.project.registry,
                segments=self.request.segments
                if include_segments and self.options.outputs.get("segments")
                else None,
                **self._frozen_scoring,
            )
        objective = self.request.trainer.optimize
        if objective not in report.scalars:
            raise ValueError(f"Undefined objective {objective}: {report.undefined.get(objective)}")
        return report

    def collect_fit_diagnostics(self, fit, *, unselected=False):
        """Unselected fits may only contribute diagnostics explicitly requested for all."""
        collected = {}
        if not unselected and "sampling" in fit:
            collected["sampling"] = fit["sampling"]
        for name in ("training_history", "feature_importance"):
            config = self.options.outputs.get(name)
            if not config:
                continue
            scope = config.get("scope") if isinstance(config, dict) else config
            if unselected and scope != "all":
                continue
            value = fit.get(name)
            if not isinstance(value, pd.DataFrame):
                collected[name] = value or {"status": "unavailable", "reason": "No data returned"}
                continue
            frame = value.copy()
            required = (
                {"step", "split", "metric", "value"}
                if name == "training_history"
                else {"feature", "source_feature", "method", "scale", "value"}
            )
            if missing := required - set(frame):
                collected[name] = {
                    "status": "warning",
                    "reason": f"Missing fields {sorted(missing)}",
                }
                continue
            if name == "feature_importance":
                frame = frame.sort_values("value", key=abs, ascending=False, kind="stable")
                frame["rank"] = range(1, len(frame) + 1)
                if isinstance(config, dict) and config.get("top_k"):
                    frame = frame.head(config["top_k"])
            collected[name] = frame.reset_index(drop=True)
        return collected

    def collect_diagnostics(self, fit, predictions):
        collected = self.collect_fit_diagnostics(fit)
        if self.options.outputs.get("predictions"):
            frame = predictions.fields.copy()
            if predictions.probabilities is not None:
                matrix = predictions.probabilities.add_prefix("probability.")
                frame = frame.join(matrix)
            collected["predictions"] = frame
        return collected
