"""Project networks that defer importing Torch until construction."""

from machine_learning_lib import register
from machine_learning_lib.pipeline.estimators.torch import TorchEstimator


@register.estimator("sales_net", dependency="torch")
class SalesNet(TorchEstimator):
    problem = "binary"
    output = "logits"

    def __init__(self, width: int = 64):
        super().__init__()
        self.width = width

    def build_network(self, schema):
        from torch import nn

        return nn.Sequential(
            nn.Linear(schema.numeric_width, self.width),
            nn.ReLU(),
            nn.Linear(self.width, 1),
        )


@register.estimator("probability_net", dependency="torch")
class ProbabilityNet(SalesNet):
    output = "probability"

    def build_network(self, schema):
        from torch import nn

        return nn.Sequential(super().build_network(schema), nn.Sigmoid())
