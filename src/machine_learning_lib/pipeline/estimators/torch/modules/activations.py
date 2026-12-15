"""Hidden-layer activations shared by the dense and transformer blocks."""

from torch import nn

from .._parameters import Activation

_ACTIVATIONS = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "tanh": nn.Tanh,
    "mish": nn.Mish,
    "leaky_relu": nn.LeakyReLU,
}


def make_activation(name: Activation) -> nn.Module:
    try:
        return _ACTIVATIONS[name]()
    except KeyError:
        raise ValueError(f"Unknown activation {name!r}") from None
