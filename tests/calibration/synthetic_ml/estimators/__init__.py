"""A deterministic score for testing held-out calibration independently of training."""

from machine_learning_lib import Estimator, Predictions, register
from machine_learning_lib.types import Capabilities


@register.estimator("fixed_score")
class FixedScore(Estimator):
    capabilities = Capabilities(frozenset({"binary"}), frozenset({"score"}), 1)

    def fit(self, batch, *, context):
        assert batch.context is batch.inference_context is None
        self.training_keys = batch.keys
        return self

    def predict(self, batch):
        assert batch.context is batch.inference_context is batch.y is None
        return Predictions(batch.X[["signal"]].rename(columns={"signal": "score"}))

    def save(self, writer):
        writer.write_bytes("signal", b"v1")

    @classmethod
    def load(cls, reader):
        if reader.read_bytes("signal") != b"v1":
            raise ValueError("Unexpected fixed score version")
        return cls()
