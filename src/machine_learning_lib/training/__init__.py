"""Fit one pipeline on the supplied training rows and collect diagnostics."""

import numpy as np
import pandas as pd

from ..data.expressions import parse_condition
from ..pipeline import BasePipeline
from ..pipeline.columns import logical_types
from ..registry import Registry
from ..types import Batch, Diagnostics, FeatureSchema, FitContext, TrainerSpec
from .samplers import sample_rows


def _counts(batch: Batch) -> dict:
    classes = {str(label): int(count) for label, count in batch.y.value_counts().items()}
    return {
        "rows": len(batch.keys),
        "classes": classes,
        "proportions": {label: count / len(batch.keys) for label, count in classes.items()},
    }


class Trainer:
    def __init__(
        self,
        spec: TrainerSpec,
        *,
        positive_class: int | str | None = None,
        diagnostics: frozenset[str] = frozenset(),
        registry: Registry | None = None,
    ):
        self.spec = spec
        self.positive_class = positive_class
        self.diagnostics = diagnostics
        self.registry = registry or Registry()

    def _select(self, raw: Batch, transformed: Batch, diagnostics: dict) -> Batch:
        if self.spec.train_filters:
            frame = raw.X
            if raw.context is not None:
                frame = frame.join(raw.context.drop(columns=frame.columns, errors="ignore"))
            types = {"numeric": "DOUBLE", "string": "VARCHAR", "boolean": "BOOLEAN"}
            schema = {k: types.get(v, v) for k, v in logical_types(frame).items()}
            for name, dtype in frame.dtypes.items():
                if dtype == object and pd.api.types.infer_dtype(frame[name], skipna=True) == "date":
                    schema[name] = "DATE"
            mask = pd.Series(True, index=raw.keys)
            for condition in self.spec.train_filters:
                mask &= parse_condition(condition, schema).evaluate(frame).fillna(False)
            if not mask.any():
                raise ValueError("No estimator rows remain after training filters")
            transformed = Batch(
                transformed.X.loc[mask],
                transformed.y.loc[mask],
                None if transformed.sample_weight is None else transformed.sample_weight.loc[mask],
            )
        if transformed.sample_weight is not None:
            weights = transformed.sample_weight
            if (
                weights.isna().any()
                or not np.isfinite(weights).all()
                or (weights < 0).any()
                or not weights.sum()
            ):
                raise ValueError("Expected finite nonnegative sample weights with a positive total")
        sampling = self.spec.sampling
        if sampling is None:
            return transformed
        sampler = self.registry.lookup("sampler", sampling.name).create(**sampling.parameters)
        sampled = sample_rows(sampler, transformed, self.spec.seed)
        diagnostics["sampling"] = {
            "name": sampling.name,
            "seed": self.spec.seed,
            "input": _counts(raw),
            "filtered": _counts(transformed),
            "output": _counts(sampled),
        }
        return sampled

    def fit(
        self,
        pipeline: BasePipeline,
        train: Batch,
        *,
        calibration: Batch | None = None,
        correction: Batch | None = None,
        stopping: Batch | None = None,
    ) -> Diagnostics:
        names = tuple(train.X.columns)
        schema = FeatureSchema(
            names=names,
            logical_types=train.X.dtypes.astype(str).to_dict(),
            generated_names=names,
            source_columns={name: name for name in names},
        )
        context = FitContext(
            seed=self.spec.seed,
            schema=schema,
            problem=pipeline.problem,
            positive_class=self.positive_class,
            diagnostics=self.diagnostics,
            stopping=stopping,
            patience=self.spec.patience,
            max_epochs=self.spec.max_epochs,
            batch_size=self.spec.batch_size,
            shuffle=self.spec.shuffle,
            loss=self.spec.loss,
            optimizer=self.spec.optimizer,
            learning_rate=self.spec.learning_rate,
            device=self.spec.device,
        )
        diagnostics = {}
        pipeline.fit(
            Batch(train.X, train.y, train.sample_weight),
            context=context,
            select=lambda transformed: self._select(train, transformed, diagnostics),
            calibration=calibration,
            correction=correction,
        )
        for name in self.diagnostics:
            if name not in {"feature_importance", "training_history"}:
                continue
            if not getattr(pipeline.estimator.capabilities, name):
                diagnostics[name] = {"status": "unavailable", "reason": "Unsupported by estimator"}
                continue
            try:
                diagnostics[name] = getattr(pipeline.estimator, name)()
            except Exception as exc:  # noqa: BLE001 - optional diagnostics cannot invalidate a fit
                diagnostics[name] = {"status": "warning", "reason": str(exc)}
        return diagnostics
