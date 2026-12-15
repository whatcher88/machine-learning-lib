"""Dense hidden layers for tabular networks."""

from torch import nn

from .._parameters import Activation
from .activations import make_activation


class StandardBlock(nn.Sequential):
    """Linear projection, hidden activation and dropout."""

    def __init__(
        self, input_dim: int, output_dim: int, activation: Activation = "relu", dropout: float = 0.0
    ):
        super().__init__(
            nn.Linear(input_dim, output_dim), make_activation(activation), nn.Dropout(dropout)
        )
