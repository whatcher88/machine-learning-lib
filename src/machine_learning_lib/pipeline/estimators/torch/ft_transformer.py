"""Feature-token transformer for numeric and categorical columns."""

from collections.abc import Mapping

from pydantic import PositiveInt

from machine_learning_lib import register
from machine_learning_lib.types import FeatureSchema

from ._parameters import Activation, Dropout, Hidden
from .base import TorchEstimator


@register.estimator("ft_transformer", dependency="torch")
class FTTransformer(TorchEstimator):
    """Attend across feature tokens, then predict with a linear or multilayer head."""

    def __init__(
        self,
        embedding_dim: PositiveInt = 16,
        num_heads: PositiveInt = 4,
        depth: PositiveInt = 2,
        ff_mult: PositiveInt = 4,
        attention_dropout: Dropout = 0.0,
        dropout: Dropout = 0.1,
        hidden: Hidden | None = None,
        activation: Activation = "relu",
        residual: bool = False,
    ):
        super().__init__()
        if num_heads < 1 or embedding_dim % num_heads:
            raise ValueError("embedding_dim must be divisible by a positive num_heads")
        if residual and not hidden:
            raise ValueError("A residual head requires at least one hidden layer")
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.depth = depth
        self.ff_mult = ff_mult
        self.attention_dropout = attention_dropout
        self.dropout = dropout
        self.hidden = None if hidden is None else list(hidden)
        self.activation = activation
        self.residual = residual

    @classmethod
    def validate_parameters(cls, problem: str, parameters: Mapping[str, object]) -> None:
        """Check cross-field constraints before the worker needs to import Torch."""
        cls(**parameters)

    def build_network(self, schema: FeatureSchema):
        from .networks import FTTransformerNetwork

        return FTTransformerNetwork(**self._network_dimensions(schema), **self.architecture())
