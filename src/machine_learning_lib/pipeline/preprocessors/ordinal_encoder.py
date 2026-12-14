"""Deterministic integer codes for observed levels, missing and unseen values."""

import pandas as pd
from pandas import DataFrame, Series

from machine_learning_lib import Preprocessor, register


@register.preprocessor("ordinal_encoder")
class OrdinalEncoder(Preprocessor):
    """Code missing as 0, unseen as 1 and sorted observed levels from 2 onward."""

    def fit(self, X: DataFrame, y: Series):
        self.state = {key: sorted(X[key].dropna().unique().tolist()) for key in X}
        return self

    def vocabularies(self):
        return {key: tuple(levels) for key, levels in self.state.items()}

    def transform(self, X: DataFrame) -> DataFrame:
        output = {}
        for key in X:
            codes = pd.Index(self.state[key]).get_indexer(X[key]) + 2
            codes[X[key].isna().to_numpy()] = 0
            output[key] = codes
        return DataFrame(output, index=X.index)
