"""Fill missing features with constants compatible with each column's logical type."""

from math import isfinite

import pandas as pd
from pandas import DataFrame, Series

from machine_learning_lib import Preprocessor, register


@register.preprocessor("constant_imputer")
class ConstantImputer(Preprocessor):
    def __init__(self, value: str | int | float | bool):  # noqa: PYI041 - preserve integer flags
        self.value = value

    def fit(self, X: DataFrame, y: Series):
        self.state = {key: self._constant(X[key]) for key in X}
        return self

    def _constant(self, column: Series):
        value = self.value
        dtype = column.dtype
        if isinstance(dtype, pd.CategoricalDtype):
            dtype = dtype.categories.dtype
        if pd.api.types.is_bool_dtype(dtype):
            if type(value) in (bool, int) and value in (0, 1):
                return bool(value)
        elif pd.api.types.is_numeric_dtype(dtype):
            if type(value) in (float, int) and isfinite(value):
                return value
        elif pd.api.types.is_string_dtype(dtype) and isinstance(value, str):
            return value
        raise ValueError(f"Invalid constant {value!r} for {column.name!r} ({dtype})")

    def transform(self, X: DataFrame) -> DataFrame:
        output = {}
        for key in X:
            column, value = X[key], self.state[key]
            if isinstance(column.dtype, pd.CategoricalDtype):
                if value not in column.cat.categories:
                    column = column.cat.add_categories([value])
            elif not isinstance(value, bool) and isinstance(value, (float, int)):
                # Support negative defaults on unsigned or nullable integer columns.
                column = column.astype("float64")
            output[key] = column.fillna(value)
        return DataFrame(output, index=X.index)
