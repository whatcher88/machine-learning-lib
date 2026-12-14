"""Feature-token transformer with a direct numeric path to the prediction head."""

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from .._parameters import Activation
from ..modules import CategoricalEmbedding, NumericalEmbedding, TransformerBlock
from .mlp import DenseHead


class FTTransformerNetwork(nn.Module):
    """Contextualize feature tokens and combine them with the original numeric values."""

    def __init__(
        self,
        numeric_width: int,
        vocab_sizes: Sequence[int],
        outputs: int,
        *,
        embedding_dim: int = 16,
        num_heads: int = 4,
        depth: int = 2,
        ff_mult: int = 4,
        attention_dropout: float = 0.0,
        dropout: float = 0.1,
        hidden: Sequence[int] | None = None,
        activation: Activation = "relu",
        residual: bool = False,
    ):
        super().__init__()
        self.categorical = CategoricalEmbedding(vocab_sizes, embedding_dim)
        self.numerical = NumericalEmbedding(numeric_width, embedding_dim)
        self.encoder = nn.Sequential(
            *(
                TransformerBlock(
                    embedding_dim, num_heads, ff_mult, attention_dropout, dropout, activation
                )
                for _ in range(depth)
            )
        )
        width = (len(vocab_sizes) + numeric_width) * embedding_dim + numeric_width
        self.head = DenseHead(width, outputs, hidden or (), activation, dropout, residual)

    def forward(self, numeric: Tensor, categorical: Tensor | None = None) -> Tensor:
        tokens = self.numerical(numeric)
        if self.categorical:
            tokens = torch.cat((self.categorical(categorical), tokens), dim=1)
        encoded = self.encoder(tokens).flatten(1)
        return self.head(torch.cat((encoded, numeric), dim=1))
