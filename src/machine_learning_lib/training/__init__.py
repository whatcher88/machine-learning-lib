"""Fit one pipeline on the supplied training rows and collect diagnostics."""

import numpy as np
import pandas as pd

from ..data.expressions import parse_condition
from ..pipeline import BasePipeline
from ..pipeline.columns import logical_types
from ..registry import Registry
from ..types import Batch, Diagnostics, FeatureSchema, FitContext, TrainerSpec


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

    def _select(self, raw: Batch, transformed: Batch) -> Batch:
        if self.spec.train_filters:
            frame = raw.X
            if raw.context is not None:
                frame = frame.join(raw.context)
            types = {"numeric": "DOUBLE", "string": "VARCHAR", "boolean": "BOOLEAN"}
            schema = {k: types.get(v, v) for k, v in logical_types(frame).items()}
            mask = pd.Series(True, index=raw.keys)
            for condition in self.spec.train_filters:
                mask &= parse_condition(condition, schema).evaluate(frame).fillna(False)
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
        if transformed.sample_weight is not None:
            raise ValueError("Sampling and weights require explicit alignment")
        sampler = self.registry.lookup("sampler", sampling.name).create(**sampling.parameters)
        sampled = sampler.sample(transformed, self.spec.seed)
        if not sampled.keys.isin(transformed.keys).all():
            raise ValueError("Sampling must preserve source keys")
        return Batch(transformed.X.loc[sampled.keys], transformed.y.loc[sampled.keys])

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
        )
        pipeline.fit(
            Batch(train.X, train.y, train.sample_weight),
            context=context,
            select=lambda transformed: self._select(train, transformed),
            calibration=calibration,
            correction=correction,
        )
        diagnostics = {}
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
