"""Load the two tutorial datasets from scikit-learn and freeze a test set once."""

import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from machine_learning_lib import DatasetSource, register


def _freeze_test(rows: pd.DataFrame, stratify: pd.Series | None) -> pd.DataFrame:
    """Mark 20% of rows as the final test set. The seed keeps the same rows every time."""
    _, test = train_test_split(rows.index, test_size=0.2, random_state=2026, stratify=stratify)
    return rows.assign(split="train").assign(split=lambda r: r.split.mask(r.index.isin(test), "test"))


@register.source("titanic")
class Titanic(DatasetSource):
    """1,309 passengers. scikit-learn downloads the table once and caches it."""

    def read(self, spec) -> pd.DataFrame:
        rows = fetch_openml("titanic", version=1, as_frame=True).frame
        rows = rows.rename(columns={"home.dest": "home_dest"})
        for column in ("sex", "embarked", "name"):
            rows[column] = rows[column].astype("string")
        rows["survived"] = rows["survived"].astype(int)
        rows.insert(0, "passenger_id", range(1, len(rows) + 1))
        return _freeze_test(rows, stratify=rows["survived"])


@register.source("house_prices")
class HousePrices(DatasetSource):
    """1,460 homes sold in Ames, Iowa, between 2006 and 2010."""

    def read(self, spec) -> pd.DataFrame:
        rows = fetch_openml("house_prices", version=1, as_frame=True).frame
        for column in rows.select_dtypes(exclude="number"):
            rows[column] = rows[column].astype("string")
        return _freeze_test(rows, stratify=None)
