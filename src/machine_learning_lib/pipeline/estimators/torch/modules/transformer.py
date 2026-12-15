"""Pre-normalized self-attention across the columns of each row."""

from torch import Tensor, nn

from .._parameters import Activation
from .activations import make_activation


class TransformerBlock(nn.Module):
    """One attention and feed-forward update, each with a residual connection."""

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        ff_mult: int = 4,
        attention_dropout: float = 0.0,
        dropout: float = 0.1,
        activation: Activation = "relu",
    ):
        super().__init__()
        self.attention_norm = nn.LayerNorm(embedding_dim)
        self.attention = nn.MultiheadAttention(
            embedding_dim, num_heads, dropout=attention_dropout, batch_first=True
        )
        self.feed_forward = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, embedding_dim * ff_mult),
            make_activation(activation),
            nn.Linear(embedding_dim * ff_mult, embedding_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        tokens = self.attention_norm(x)
        update, _ = self.attention(tokens, tokens, tokens, need_weights=False)
        x = x + update
        return x + self.feed_forward(x)
