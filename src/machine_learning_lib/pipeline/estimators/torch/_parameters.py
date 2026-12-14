"""Shared architecture constraints for registry validation without importing Torch."""

from typing import Annotated, Literal

from pydantic import Field, PositiveInt

Activation = Literal["relu", "gelu", "tanh", "mish", "leaky_relu"]
Dropout = Annotated[float, Field(ge=0, lt=1)]
Hidden = Annotated[list[PositiveInt], Field(min_length=1)]
