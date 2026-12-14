"""Built-in and project-defined tabular networks. Torch loads on selection."""

from .base import TorchEstimator
from .mlp import TabularMLP

__all__ = ["TabularMLP", "TorchEstimator"]
