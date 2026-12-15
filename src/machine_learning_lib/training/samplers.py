"""Fit-only row sampling with explicit source identities and weight validation."""

from math import ceil
from typing import Annotated

import numpy as np
import pandas as pd
from pydantic import Field

from .. import register
from ..types import Batch


def _ratio(value: float) -> float:
    if type(value) not in (int, float) or not 0 < value <= 1:
        raise ValueError("Expected minority_to_majority in (0, 1]")
    return value


def _counts(batch: Batch) -> pd.Series:
    counts = batch.y.value_counts()
    counts = counts[counts > 0]
    if len(counts) != 2:
        raise ValueError("Random class balancing requires two classes")
    if batch.sample_weight is not None:
        raise ValueError("Sampling and weights require explicit alignment")
    return counts


@register.sampler("random_under")
class RandomUnderSampler:
    supports_sample_weight = False

    def __init__(self, minority_to_majority: Annotated[float, Field(gt=0, le=1)] = 1.0):
        self.ratio = _ratio(minority_to_majority)

    def sample(self, batch: Batch, seed: int) -> Batch:
        counts = _counts(batch)
        maximum = int(counts.min() / self.ratio)
        selected = pd.concat(
            [
                rows.sample(min(len(rows), maximum), random_state=seed)
                for _, rows in batch.y.groupby(batch.y, observed=True)
            ]
        )
        keys = batch.keys[batch.keys.isin(selected.index)]
        return Batch(batch.X.loc[keys], batch.y.loc[keys])


@register.sampler("random_over")
class RandomOverSampler:
    supports_sample_weight = False

    def __init__(self, minority_to_majority: Annotated[float, Field(gt=0, le=1)] = 1.0):
        self.ratio = _ratio(minority_to_majority)

    def sample(self, batch: Batch, seed: int) -> Batch:
        counts = _counts(batch)
        extra = max(0, ceil(counts.max() * self.ratio) - counts.min())
        minority = np.flatnonzero(batch.y.eq(counts.idxmin()))
        draws = np.random.default_rng(seed).choice(minority, size=extra, replace=True)
        positions = np.concatenate([np.arange(len(batch.keys)), draws])
        original = batch.keys.take(positions)
        # Output keys add an occurrence counter. Every original key, including a
        # composite one, remains directly available in the aligned source series.
        occurrences = pd.Series(positions).groupby(positions, sort=False).cumcount()
        keys = pd.MultiIndex.from_arrays(
            [*(original.get_level_values(i) for i in range(original.nlevels)), occurrences],
            names=[*original.names, "occurrence"],
        )
        return Batch(
            batch.X.iloc[positions].set_axis(keys),
            batch.y.iloc[positions].set_axis(keys),
            source_keys=pd.Series(original.tolist(), index=keys, name="source_key"),
        )


def sample_rows(sampler, batch: Batch, seed: int) -> Batch:
    """Bind sampler outputs back to the filtered fold and verify row-by-row alignment."""
    weights = batch.sample_weight
    if weights is not None and getattr(sampler, "supports_sample_weight", False) is not True:
        raise ValueError("Sampling and weights require explicit alignment")

    # Keep an untouched reference even if project code edits its input in place.
    private = Batch(batch.X.copy(), batch.y.copy(), weights.copy() if weights is not None else None)
    result = sampler.sample(private, seed)
    if not isinstance(result, Batch) or not len(result.keys):
        raise ValueError("Sampler must return a nonempty Batch")
    lineage = result.source_keys
    if lineage is None:
        lineage = pd.Series(result.keys.tolist(), index=result.keys, name="source_key")
    positions = batch.keys.get_indexer(lineage.tolist())
    if (positions < 0).any():
        raise ValueError("Sampler produced unknown source keys")
    if not result.X.columns.equals(batch.X.columns):
        raise ValueError("Sampler changed the feature schema")
    if not getattr(sampler, "generates_samples", False) and not result.X.equals(
        batch.X.iloc[positions].set_axis(result.keys)
    ):
        raise ValueError("Sampled features disagree with source lineage")
    if result.y is None or not result.y.equals(batch.y.iloc[positions].set_axis(result.keys)):
        raise ValueError("Sampled targets disagree with source lineage")
    if weights is not None:
        if (
            result.sample_weight is None
            or not result.sample_weight.equals(weights.iloc[positions].set_axis(result.keys))
            or not result.sample_weight.sum()
        ):
            raise ValueError("Sampling must preserve aligned weights with a positive total")
    elif result.sample_weight is not None:
        raise ValueError("Sampling cannot introduce weights")
    return Batch(result.X, result.y, result.sample_weight, source_keys=lineage)
