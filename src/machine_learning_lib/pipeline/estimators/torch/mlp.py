"""Tabular multilayer perceptron with per-column categorical embeddings."""

from typing import Annotated, Literal

from pydantic import Field

from machine_learning_lib import register
from machine_learning_lib.types import FeatureSchema

from .base import TorchEstimator


@register.estimator("tabular_mlp", dependency="torch")
class TabularMLP(TorchEstimator):
    def __init__(
        self,
        hidden: Annotated[list[Annotated[int, Field(gt=0)]], Field(min_length=1)] | None = None,
        dropout: Annotated[float, Field(ge=0, lt=1)] = 0.0,
        activation: Literal["relu", "gelu", "tanh"] = "relu",
        embedding_dim: Annotated[int, Field(gt=0)] = 4,
    ):
        super().__init__()
        self.hidden = [64, 32] if hidden is None else list(hidden)
        self.dropout = dropout
        self.activation = activation
        self.embedding_dim = embedding_dim

    def build_network(self, schema: FeatureSchema):
        import torch
        from torch import nn

        activation = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh}[self.activation]
        embeddings = [
            nn.Embedding(len(schema.vocabularies[name]) + 2, self.embedding_dim)
            for name in self._layout.categorical
        ]
        width = schema.numeric_width + len(embeddings) * self.embedding_dim
        layers = []
        for size in self.hidden:
            layers.extend([nn.Linear(width, size), activation(), nn.Dropout(self.dropout)])
            width = size
        outputs = len(self._layout.classes) if self._layout.problem == "multiclass" else 1
        layers.append(nn.Linear(width, outputs))

        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                self.embeddings = nn.ModuleList(embeddings)
                self.layers = nn.Sequential(*layers)

            def forward(self, numeric, categorical=None):
                if not self.embeddings:
                    return self.layers(numeric)
                columns = [emb(categorical[:, i]) for i, emb in enumerate(self.embeddings)]
                return self.layers(torch.cat([numeric, *columns], dim=1))

        return Network()
