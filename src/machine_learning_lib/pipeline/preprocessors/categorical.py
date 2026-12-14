"""Encode training categories in a stable order, reserving a separate missing indicator."""

from typing import Literal

from pandas import DataFrame, Series

from machine_learning_lib import Preprocessor, register


@register.preprocessor("one_hot_encoder")
class OneHotEncoder(Preprocessor):
    def __init__(self, handle_unknown: Literal["ignore", "error"] = "ignore"):
        self.handle_unknown = handle_unknown

    def fit(self, X: DataFrame, y: Series):
        # A pandas Categorical may carry categories from outside this fold.
        self.state = {name: sorted(X[name].dropna().unique().tolist()) for name in X}
        return self

    def vocabularies(self):
        return {key: tuple(values) for key, values in self.state.items()}

    def source_columns(self, inputs):
        return {
            f"{key}__{index}": key
            for key in inputs
            for index in [*range(len(self.state[key])), "missing"]
        }

    def transform(self, X: DataFrame) -> DataFrame:
        columns = {}
        for key, categories in self.state.items():
            series = X[key]
            if self.handle_unknown == "error" and not series.dropna().isin(categories).all():
                raise ValueError(f"Unseen category in {key}")
            for index, value in enumerate(categories):
                columns[f"{key}__{index}"] = series.eq(value).fillna(False).astype(float)
            columns[f"{key}__missing"] = series.isna().astype(float)
        return DataFrame(columns, index=X.index)
