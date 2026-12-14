"""Column-wise transforms whose fitted state consists of numeric summaries."""

from typing import Literal

import numpy as np
from pandas import DataFrame, Series

from machine_learning_lib import Preprocessor, register


def _numeric(X: DataFrame) -> DataFrame:
    if any(dtype.kind not in "iuf" for dtype in X.dtypes):
        raise ValueError(f"Expected numeric features, got {list(X)}")
    return X.astype("float64")


@register.preprocessor("imputer")
class Imputer(Preprocessor):
    def __init__(self, strategy: Literal["median", "mean"] = "median"):
        self.strategy = strategy

    def fit(self, X: DataFrame, y: Series):
        values = _numeric(X)
        fill = values.median() if self.strategy == "median" else values.mean()
        if not np.isfinite(fill).all():
            raise ValueError("Cannot impute a column without finite training values")
        self.state = fill.to_dict()
        return self

    def transform(self, X: DataFrame) -> DataFrame:
        return _numeric(X).fillna(self.state)


@register.preprocessor("standard_scaler")
class StandardScaler(Preprocessor):
    def fit(self, X: DataFrame, y: Series):
        from sklearn.preprocessing import StandardScaler as Scaler

        values = _numeric(X)
        if values.isna().all().any():
            raise ValueError("Cannot scale a column without training values")
        scaler = Scaler().fit(values)
        self.state = {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()}
        return self

    def transform(self, X: DataFrame) -> DataFrame:
        return (_numeric(X) - self.state["mean"]) / self.state["scale"]
