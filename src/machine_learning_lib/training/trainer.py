"""Fit one pipeline on the supplied training rows and collect diagnostics."""

from collections.abc import Sequence
from copy import deepcopy
from functools import wraps
from math import isfinite
from time import perf_counter
from typing import Protocol

import numpy as np
import pandas as pd

from .. import register
from ..data.expressions import parse_condition
from ..pipeline.columns import logical_types
from ..registry import Registry
from ..types import Batch, FeatureSchema, FitContext, TrainerSpec
from .result import FitResult, P
from .samplers import sample_rows


class Sampler(Protocol):
    def sample(self, batch: Batch, seed: int) -> Batch: ...


def _counts(batch: Batch) -> dict:
    classes = {str(label): int(count) for label, count in batch.y.value_counts().items()}
    return {
        "rows": len(batch.keys),
        "classes": classes,
        "proportions": {label: count / len(batch.keys) for label, count in classes.items()},
    }


def _accept_legacy_batches(method):
    """Translate old keyword names before binding the public fit signature."""

    @wraps(method)
    def fit(*args, **kwargs):
        for old in ("train", "stopping", "calibration", "correction"):
            if old in kwargs:
                new = f"{old}_data"
                if new in kwargs:
                    raise TypeError(f"Supply only {new}, not both {new} and {old}")
                kwargs[new] = kwargs.pop(old)
        return method(*args, **kwargs)

    return fit


class Trainer:
    def __init__(
        self,
        spec: TrainerSpec | None = None,
        *,
        seed: int | None = None,
        patience: int | None = None,
        sampler: Sampler | None = None,
        train_filters: Sequence[str] = (),
        max_epochs: int | None = None,
        batch_size: int | None = None,
        shuffle: bool | None = None,
        loss: str | None = None,
        optimizer: str | None = None,
        learning_rate: float | None = None,
        device: str | None = None,
        positive_class: int | str | None = None,
        diagnostics: frozenset[str] | None = None,
        registry: Registry | None = None,
    ):
        """Use either a resolved policy or direct options to configure fitting."""
        self.spec = spec
        self.positive_class = positive_class
        self.registry = registry or Registry()
        if diagnostics is None:
            diagnostics = (
                frozenset({"training_history", "feature_importance"})
                if spec is None
                else frozenset()
            )
        self.diagnostics = diagnostics
        options = {
            "patience": patience,
            "max_epochs": max_epochs,
            "batch_size": batch_size,
            "shuffle": shuffle,
            "loss": loss,
            "optimizer": optimizer,
            "learning_rate": learning_rate,
            "device": device,
        }
        if spec is not None:
            if (
                sampler is not None
                or seed is not None
                or train_filters
                or any(value is not None for value in options.values())
            ):
                raise ValueError("Use either TrainerSpec or direct training options")
            seed, train_filters = spec.seed, spec.train_filters
            options = {name: getattr(spec, name) for name in options}
        self.seed = 0 if seed is None else seed
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("Expected a seed in [0, 2**32)")
        for name in ("patience", "max_epochs", "batch_size"):
            value = options[name]
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"Expected positive {name}")
        rate = options["learning_rate"]
        if rate is not None and (type(rate) not in (int, float) or not isfinite(rate) or rate <= 0):
            raise ValueError("Expected a finite positive learning rate")
        if sampler is not None and not callable(getattr(sampler, "sample", None)):
            raise TypeError("Expected a sampler with sample(batch, seed)")
        if isinstance(train_filters, str):
            raise TypeError("Expected a sequence of training filters")
        self.train_filters = tuple(train_filters)
        self.sampler = deepcopy(sampler)
        # Omitted values use the FitContext defaults for all estimator families.
        self._options = {name: value for name, value in options.items() if value is not None}

    def _select(self, raw: Batch, transformed: Batch, diagnostics: dict) -> Batch:
        if self.train_filters:
            frame = raw.X
            if raw.context is not None:
                frame = frame.join(raw.context.drop(columns=frame.columns, errors="ignore"))
            types = {"numeric": "DOUBLE", "string": "VARCHAR", "boolean": "BOOLEAN"}
            schema = {k: types.get(v, v) for k, v in logical_types(frame).items()}
            for name, dtype in frame.dtypes.items():
                if (
                    pd.api.types.is_object_dtype(dtype)
                    and pd.api.types.infer_dtype(frame[name], skipna=True) == "date"
                ):
                    schema[name] = "DATE"
            mask = pd.Series(True, index=raw.keys)
            for condition in self.train_filters:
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
        if self.sampler is not None:
            sampler = deepcopy(self.sampler)
            declaration = register.declaration(type(sampler))
            name = declaration.name if declaration else type(sampler).__name__
        elif self.spec is not None and self.spec.sampling is not None:
            sampling = self.spec.sampling
            name = sampling.name
            sampler = self.registry.lookup("sampler", name).create(**sampling.parameters)
        else:
            return transformed
        sampled = sample_rows(sampler, transformed, self.seed)
        diagnostics["sampling"] = {
            "name": name,
            "seed": self.seed,
            "input": _counts(raw),
            "filtered": _counts(transformed),
            "output": _counts(sampled),
        }
        return sampled

    @_accept_legacy_batches
    def fit(
        self,
        pipeline: P,
        train_data: Batch,
        *,
        stopping_data: Batch | None = None,
        calibration_data: Batch | None = None,
        correction_data: Batch | None = None,
    ) -> FitResult[P]:
        """Fit an independent copy, leaving the input recipe unfitted.

        Sampling affects only train_data. Use disjoint labeled batches to select
        a stopping checkpoint, fit the pipeline's calibrator, or learn a correction.
        """
        return self.fit_in_place(
            pipeline.fresh(),
            train_data,
            stopping_data=stopping_data,
            calibration_data=calibration_data,
            correction_data=correction_data,
        )

    @_accept_legacy_batches
    def fit_in_place(
        self,
        pipeline: P,
        train_data: Batch,
        *,
        stopping_data: Batch | None = None,
        calibration_data: Batch | None = None,
        correction_data: Batch | None = None,
    ) -> FitResult[P]:
        """Fit the supplied new pipeline once, returning it as result.pipeline."""
        start = perf_counter()
        if not isinstance(train_data, Batch):
            raise TypeError("Expected train_data to be a Batch")
        for name, batch in (
            ("stopping_data", stopping_data),
            ("calibration_data", calibration_data),
            ("correction_data", correction_data),
        ):
            if batch is not None and not isinstance(batch, Batch):
                raise TypeError(f"Expected {name} to be a Batch")
        names = tuple(train_data.X.columns)
        schema = FeatureSchema(
            names=names,
            logical_types=train_data.X.dtypes.astype(str).to_dict(),
            generated_names=names,
            source_columns={name: name for name in names},
        )
        context = FitContext(
            seed=self.seed,
            schema=schema,
            problem=pipeline.problem,
            positive_class=self.positive_class,
            diagnostics=self.diagnostics,
            stopping=stopping_data,
            **self._options,
        )
        diagnostics = {}
        pipeline.fit(
            Batch(train_data.X, train_data.y, train_data.sample_weight),
            context=context,
            select=lambda transformed: self._select(train_data, transformed, diagnostics),
            calibration=calibration_data,
            correction=correction_data,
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
        return FitResult(pipeline, diagnostics, perf_counter() - start)
