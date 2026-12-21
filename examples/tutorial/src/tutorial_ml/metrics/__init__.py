"""Accuracy on the predicted label, the score Kaggle uses for Titanic."""

import numpy as np

from machine_learning_lib import register


@register.metric("binary_accuracy", input="label", direction="max", unit="fraction")
def binary_accuracy(actual, predicted, *, sample_weight=None) -> float:
    """Share of passengers whose predicted label matches what happened."""
    return float(np.average(np.asarray(actual) == np.asarray(predicted), weights=sample_weight))
