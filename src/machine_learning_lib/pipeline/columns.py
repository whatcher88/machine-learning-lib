"""Fit column groups independently and preserve the mapping back to raw inputs."""

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd
from pandas import DataFrame, Series

from ..contracts import Preprocessor
from ..types import FeatureSchema


def logical_types(X: DataFrame) -> dict[str, str]:
    def kind(series):
        if isinstance(series.dtype, pd.CategoricalDtype):
            series = series.cat.categories
        if series.dtype.kind in "iuf":
            return "numeric"
        if pd.api.types.is_bool_dtype(series):
            return "boolean"
        if pd.api.types.is_string_dtype(series.dtype):
            return "string"
        return str(series.dtype)

    return {name: kind(X[name]) for name in X}


@dataclass(frozen=True)
class ColumnGroup:
    columns: tuple[str, ...]
    steps: tuple[Preprocessor, ...]

    def __init__(self, columns: Sequence[str], steps: Sequence[Preprocessor]):
        if isinstance(columns, str):
            raise TypeError("Expected a sequence of column names")
        columns, steps = tuple(columns), tuple(steps)
        if not all(isinstance(c, str) and c for c in columns):
            raise TypeError("Expected a sequence of column names")
        if not all(isinstance(step, Preprocessor) for step in steps):
            raise TypeError("ColumnGroup steps must be Preprocessor instances")
        object.__setattr__(self, "columns", columns)
        object.__setattr__(self, "steps", steps)


class ColumnTransformer:
    def __init__(
        self, groups: tuple[ColumnGroup, ...], *, categorical: bool, separate_unknown: bool = False
    ):
        self.groups = groups
        self.categorical = categorical
        self.separate_unknown = separate_unknown
        self.schema: FeatureSchema | None = None

    def fit_transform(self, X: DataFrame, y: Series) -> DataFrame:
        if self.schema is not None:
            raise RuntimeError("Expected a fresh column transformer")
        return self._apply(X, y)

    def transform(self, X: DataFrame) -> DataFrame:
        if self.schema is None:
            raise RuntimeError("Pipeline is not fitted")
        if tuple(X) != self.schema.names:
            raise ValueError(f"Expected features in order: {self.schema.names}")
        if logical_types(X) != self.schema.logical_types:
            raise ValueError(f"Expected feature types: {self.schema.logical_types}")
        return self._apply(X, None)

    def _apply(self, X: DataFrame, target: Series | None) -> DataFrame:
        if (
            not X.index.is_unique
            or not X.columns.is_unique
            or not all(isinstance(k, str) for k in X)
        ):
            raise ValueError("Expected unique keys and named features")
        available = set(X)
        frames = []
        sources = {}
        vocabularies = {}
        for group in self.groups:
            if (
                not group.columns
                or not group.steps
                or len(set(group.columns)) != len(group.columns)
            ):
                raise ValueError("Expected distinct preprocessor columns and at least one step")
            if missing := set(group.columns) - available:
                raise ValueError(f"Unknown or repeated preprocessor features: {sorted(missing)}")
            available.difference_update(group.columns)
            frame = X[list(group.columns)].copy()
            lineage = {name: name for name in frame}
            for step in group.steps:
                inputs = tuple(frame)
                if target is not None:
                    step.fit(frame, target.copy())
                frame = step.transform(frame)
                if not isinstance(frame, DataFrame) or not frame.index.equals(X.index):
                    raise ValueError("Preprocessor must preserve feature keys in order")
                mapping = step.source_columns(inputs)
                if tuple(frame) != tuple(mapping) or not set(mapping.values()) <= lineage.keys():
                    raise ValueError("Preprocessor generated features disagree with source columns")
                vocabularies.update({lineage[k]: v for k, v in step.vocabularies().items()})
                lineage = {name: lineage[src] for name, src in mapping.items()}
            frames.append(frame)
            sources.update(lineage)

        remaining = [name for name in X if name in available]
        if remaining:
            frames.append(X[remaining])
            sources.update({name: name for name in remaining})
        transformed = pd.concat(frames, axis=1, verify_integrity=True)
        categories = [
            k for k, v in logical_types(transformed).items() if v not in ("numeric", "boolean")
        ]
        if categories and not self.categorical:
            raise ValueError(f"Estimator requires encoding categorical features: {categories}")
        for name in categories:
            levels = (
                tuple(sorted(transformed[name].dropna().unique().tolist()))
                if target is not None
                else self.schema.vocabularies[name]
            )
            vocabularies[name] = levels
            if self.separate_unknown:
                # Embedding adapters distinguish a novel value from a missing one.
                continue
            values = transformed[name].astype(object)
            transformed[name] = pd.Categorical(values.where(values.isin(levels)), categories=levels)

        schema = FeatureSchema(
            tuple(X),
            logical_types(X),
            tuple(transformed),
            sources,
            vocabularies,
            logical_types(transformed),
        )
        if target is not None:
            self.schema = schema
        elif self.schema != schema:
            raise ValueError("Transformed features disagree with the fitted schema")
        return transformed
