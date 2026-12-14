"""Fit-only samplers preserving original source keys."""

from typing import Annotated

import pandas as pd
from pydantic import Field

from .. import register
from ..types import Batch


@register.sampler("random_under")
class RandomUnderSampler:
    def __init__(self, minority_to_majority: Annotated[float, Field(gt=0, le=1)] = 1.0):
        self.ratio = minority_to_majority

    def sample(self, batch: Batch, seed: int) -> Batch:
        counts = batch.y.value_counts()
        if len(counts) != 2:
            raise ValueError("random_under requires two classes")
        maximum = int(counts.min() / self.ratio)
        selected = pd.concat([
            rows.sample(min(len(rows), maximum), random_state=seed)
            for _, rows in batch.y.groupby(batch.y, observed=True)
        ])
        keys = batch.keys[batch.keys.isin(selected.index)]
        return Batch(batch.X.loc[keys], batch.y.loc[keys])
