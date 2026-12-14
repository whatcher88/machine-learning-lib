"""Frozen type, category and target mappings for native tabular models."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from machine_learning_lib.types import (
    Batch,
    FeatureSchema,
    FitContext,
    Predictions,
    PredictionSchema,
    validate_numeric_target,
)


@dataclass(frozen=True)
class Layout:
    schema: FeatureSchema
    problem: str
    classes: tuple
    positive_class: int | str | None

    @classmethod
    def for_fit(cls, batch: Batch, context: FitContext):
        classes = tuple(context.class_mapping)
        if context.problem != "regression" and set(batch.y) != set(classes):
            raise ValueError("Expected all declared classes in training")
        return cls(context.schema, context.problem, classes, context.positive_class)

    @property
    def categorical(self):
        return tuple(
            name for name in self.schema.generated_names
            if self.schema.generated_types[name] not in {"numeric", "boolean"}
        )

    def encode(self, X: pd.DataFrame) -> pd.DataFrame:
        """Missing and unseen categories share code -1, distinct from every training level."""
        if tuple(X) != self.schema.generated_names:
            raise ValueError("Estimator features disagree with fitted schema")
        categories = self.categorical
        return pd.DataFrame(
            {
                name: pd.Categorical(X[name], categories=self.schema.vocabularies[name]).codes
                if name in categories else X[name].to_numpy(dtype=float, na_value=np.nan)
                for name in X
            },
            index=X.index,
        )

    def target(self, batch: Batch) -> np.ndarray:
        if batch.y is None or batch.y.isna().any():
            raise ValueError("Expected a non-null target for each row")
        if self.problem == "regression":
            validate_numeric_target(batch.y)
            return batch.y.to_numpy(dtype=float)
        indices = pd.Index(self.classes).get_indexer(batch.y)
        if (indices < 0).any():
            raise ValueError("Unknown class in stopping rows")
        return indices

    def predictions(self, values, keys) -> Predictions:
        if self.problem == "regression":
            return Predictions(pd.DataFrame({"value": values}, index=keys))
        if self.problem == "binary":
            # Native binary losses return P(encoded target = 1).
            positive = values if self.classes[1] == self.positive_class else 1.0 - values
            return Predictions(pd.DataFrame({"probability": positive}, index=keys))
        matrix = pd.DataFrame(values, columns=self.classes, index=keys)
        return Predictions(pd.DataFrame(index=keys), matrix)

    def check(self, inputs: FeatureSchema, outputs: PredictionSchema) -> None:
        if self != Layout(inputs, outputs.problem, outputs.classes, outputs.positive_class):
            raise ValueError("Estimator layout disagrees with pipeline schema")

    @classmethod
    def from_dict(cls, state):
        raw = state["schema"]
        schema = FeatureSchema(
            tuple(raw["names"]),
            raw["logical_types"],
            tuple(raw["generated_names"]),
            raw["source_columns"],
            {name: tuple(levels) for name, levels in raw["vocabularies"].items()},
            raw["generated_types"],
        )
        return cls(schema, state["problem"], tuple(state["classes"]), state["positive_class"])


def native_importance(schema, values, method, scale):
    names = schema.generated_names
    values = np.asarray(values, dtype=float)
    if values.shape != (len(names),) or not np.isfinite(values).all():
        raise ValueError("Expected one finite importance per transformed feature")
    return pd.DataFrame(
        {
            "feature": names,
            "source_feature": [schema.source_columns[name] for name in names],
            "method": method,
            "scale": scale,
            "value": values,
        }
    )
