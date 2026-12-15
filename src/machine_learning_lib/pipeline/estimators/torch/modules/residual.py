"""Dense residual layers with optional changes in width."""

from torch import Tensor, nn

from .._parameters import Activation
from .standard import StandardBlock


class ResidualBlock(nn.Module):
    """Learn a two-layer update to the input or its linear projection."""

    def __init__(
        self, input_dim: int, output_dim: int, activation: Activation = "relu", dropout: float = 0.0
    ):
        super().__init__()
        self.branch = nn.Sequential(
            StandardBlock(input_dim, output_dim, activation, dropout),
            nn.Linear(output_dim, output_dim),
        )
        self.skip = nn.Identity() if input_dim == output_dim else nn.Linear(input_dim, output_dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.skip(x) + self.branch(x)
