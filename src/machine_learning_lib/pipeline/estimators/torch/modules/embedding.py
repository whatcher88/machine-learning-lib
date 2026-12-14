"""Per-column embeddings in (batch, features, embedding_dim) order."""

from collections.abc import Sequence

import torch
from torch import Tensor, nn


class CategoricalEmbedding(nn.ModuleList):
    """Use a separate lookup table for each vocabulary, including its reserved IDs."""

    def __init__(self, vocab_sizes: Sequence[int], embedding_dim: int):
        super().__init__(nn.Embedding(size, embedding_dim) for size in vocab_sizes)

    def forward(self, categorical: Tensor) -> Tensor:
        return torch.stack([table(categorical[:, i]) for i, table in enumerate(self)], dim=1)


class NumericalEmbedding(nn.Module):
    """A vectorized bank of independent affine maps from scalars to tokens."""

    def __init__(self, numeric_width: int, embedding_dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(numeric_width, embedding_dim))
        self.bias = nn.Parameter(torch.empty(numeric_width, embedding_dim))
        nn.init.uniform_(self.weight, -1, 1)
        nn.init.uniform_(self.bias, -1, 1)

    def forward(self, numeric: Tensor) -> Tensor:
        return numeric.unsqueeze(-1) * self.weight + self.bias
