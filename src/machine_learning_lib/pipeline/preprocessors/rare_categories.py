"""Fold-fitted grouping for infrequent string values."""

import pandas as pd
from pandas import DataFrame, Series
from pydantic import PositiveInt

from machine_learning_lib import Preprocessor, register


@register.preprocessor("rare_categories")
class RareCategories(Preprocessor):
    """Pool infrequent training values. Leave novel values for the downstream encoder."""

    def __init__(self, min_count: PositiveInt, label: str = "__rare__"):
        if min_count < 1 or not label:
            raise ValueError("Expected positive min_count and a nonempty rare label")
        self.min_count = min_count
        self.label = label

    def fit(self, X: DataFrame, y: Series):
        self.state = {}
        for key in X:
            column = X[key]
            if not pd.api.types.is_string_dtype(column.dropna()):
                raise ValueError(f"Expected string categories in {key}")
            counts = column.dropna().astype("string").value_counts()
            if self.label in counts:
                raise ValueError(f"Rare label {self.label!r} is reserved in {key}")
            self.state[key] = sorted(counts[counts < self.min_count].index.tolist())
        return self

    def transform(self, X: DataFrame) -> DataFrame:
        output = {}
        for key in X:
            values = X[key].astype("string")
            if values.eq(self.label).any():
                raise ValueError(f"Rare label {self.label!r} is reserved in {key}")
            output[key] = values.mask(values.isin(self.state[key]), self.label)
        return DataFrame(output, index=X.index)
