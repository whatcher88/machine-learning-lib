"""Tabular multilayer perceptron with per-column categorical embeddings."""

from pydantic import PositiveInt

from machine_learning_lib import register
from machine_learning_lib.types import FeatureSchema

from ._parameters import Activation, Dropout, Hidden
from .base import TorchEstimator


@register.estimator("tabular_mlp", dependency="torch")
class TabularMLP(TorchEstimator):
    def __init__(
        self,
        hidden: Hidden | None = None,
        dropout: Dropout = 0.0,
        activation: Activation = "relu",
        embedding_dim: PositiveInt = 4,
        residual: bool = False,
    ):
        super().__init__()
        self.hidden = [64, 32] if hidden is None else list(hidden)
        self.dropout = dropout
        self.activation = activation
        self.embedding_dim = embedding_dim
        self.residual = residual

    def build_network(self, schema: FeatureSchema):
        from .networks import TabularMLPNetwork

        return TabularMLPNetwork(**self._network_dimensions(schema), **self.architecture())
