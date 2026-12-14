"""Mixed-input MLP and the shared prediction head."""

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from .._parameters import Activation
from ..modules import CategoricalEmbedding, ResidualBlock, StandardBlock


class DenseHead(nn.Sequential):
    """Map features to logits or regression values. The estimator owns probability links."""

    def __init__(
        self,
        input_dim: int,
        outputs: int,
        hidden: Sequence[int] = (),
        activation: Activation = "relu",
        dropout: float = 0.0,
        residual: bool = False,
    ):
        layers = []
        for size in hidden:
            if residual:
                layers.append(ResidualBlock(input_dim, size, activation, dropout))
            else:
                # Keep the flat layers.0, layers.3, ... keys used by v1 MLP checkpoints.
                layers.extend(StandardBlock(input_dim, size, activation, dropout))
            input_dim = size
        super().__init__(*layers, nn.Linear(input_dim, outputs))


class TabularMLPNetwork(nn.Module):
    """Concatenate numeric values with per-feature categorical embeddings."""

    def __init__(
        self,
        numeric_width: int,
        vocab_sizes: Sequence[int],
        outputs: int,
        *,
        hidden: Sequence[int] = (64, 32),
        dropout: float = 0.0,
        activation: Activation = "relu",
        embedding_dim: int = 4,
        residual: bool = False,
    ):
        super().__init__()
        self.embeddings = CategoricalEmbedding(vocab_sizes, embedding_dim)
        width = numeric_width + len(vocab_sizes) * embedding_dim
        self.layers = DenseHead(width, outputs, hidden, activation, dropout, residual)

    def forward(self, numeric: Tensor, categorical: Tensor | None = None) -> Tensor:
        if self.embeddings:
            numeric = torch.cat((numeric, self.embeddings(categorical).flatten(1)), dim=1)
        return self.layers(numeric)
