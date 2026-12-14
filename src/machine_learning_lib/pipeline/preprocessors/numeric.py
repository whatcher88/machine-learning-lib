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


@register.preprocessor("min_max_scaler")
class MinMaxScaler(Preprocessor):
    """Learn a per-column range on the fit fold and optionally clip held-out rows."""

    def __init__(self, clip: bool = False):
        self.clip = clip

    def fit(self, X: DataFrame, y: Series):
        from sklearn.preprocessing import MinMaxScaler as Scaler

        values = _numeric(X)
        if values.isna().all().any():
            raise ValueError("Cannot scale a column without training values")
        self._model = Scaler(clip=self.clip).fit(values)
        self.state = {
            "columns": list(values),
            "offset": self._model.min_.tolist(),
            "scale": self._model.scale_.tolist(),
        }
        return self

    def restore(self, reader) -> None:
        from sklearn.preprocessing import MinMaxScaler as Scaler

        super().restore(reader)
        model = Scaler(clip=self.clip)
        model.feature_names_in_ = np.asarray(self.state["columns"], dtype=object)
        model.n_features_in_ = len(model.feature_names_in_)
        model.min_ = np.asarray(self.state["offset"], dtype=float)
        model.scale_ = np.asarray(self.state["scale"], dtype=float)
        for values in (model.min_, model.scale_):
            if values.shape != (model.n_features_in_,) or not np.isfinite(values).all():
                raise ValueError("Invalid fitted min-max scaler state")
        self._model = model

    def transform(self, X: DataFrame) -> DataFrame:
        values = self._model.transform(_numeric(X))
        return DataFrame(values, columns=X.columns, index=X.index)
