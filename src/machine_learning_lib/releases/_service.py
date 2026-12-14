"""Gate a live prediction handle on a frozen, keyed reference batch."""

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from threading import Lock

import pandas as pd

from ..api.locations import read_location
from ..artifacts import verify_archive
from ..types import Batch, Predictions, PredictionSchema
from ._store import ReleaseStore, RuntimeImage


@dataclass(frozen=True)
class PredictionFixture:
    version: str
    batch: Batch
    expected: Predictions
    output_schema: PredictionSchema
    tolerance: float = 1e-8

    def __post_init__(self):
        if not self.version or not isfinite(self.tolerance) or self.tolerance < 0:
            raise ValueError("A fixture needs a version and a finite nonnegative tolerance")
        self.expected.check_keys(self.batch)

    def check(self, predictor, receipt: dict) -> None:
        if predictor.output_schema != self.output_schema:
            raise ValueError("Output schema differs from the reference fixture")
        actual = predictor.predict(self.batch.X, context=self.batch.inference_context)
        actual.check_keys(self.batch)
        receipt["rows"] = len(actual.keys)
        receipt["expected_sha256"] = _fingerprint(self.expected)
        receipt["observed_sha256"] = _fingerprint(actual)
        receipt["max_absolute_error"] = 0.0
        for observed, expected in (
            (actual.fields, self.expected.fields),
            (actual.probabilities, self.expected.probabilities),
        ):
            if observed is None and expected is None:
                continue
            if (
                observed is None
                or expected is None
                or not observed.columns.equals(expected.columns)
            ):
                raise ValueError("Unexpected prediction fields or class order")
            for key in expected.select_dtypes(include="number"):
                error = (observed[key].astype(float) - expected[key].astype(float)).abs().max()
                if not isfinite(error):
                    raise ValueError("Nonfinite prediction error")
                receipt["max_absolute_error"] = max(receipt["max_absolute_error"], float(error))
            try:
                pd.testing.assert_frame_equal(
                    observed,
                    expected,
                    check_exact=False,
                    rtol=0,
                    atol=self.tolerance,
                )
            except AssertionError as exc:
                raise ValueError("Model prediction differs from the reference fixture") from exc


def _fingerprint(predictions: Predictions) -> str:
    checksum = sha256()
    for frame in (predictions.fields, predictions.probabilities):
        if frame is not None:
            checksum.update(
                pd.util.hash_pandas_object(frame.columns).to_numpy(dtype="<u8").tobytes()
            )
            checksum.update(pd.util.hash_pandas_object(frame).to_numpy(dtype="<u8").tobytes())
    return checksum.hexdigest()


class ReleaseService:
    """Continue serving the current release while its candidate is being verified."""

    def __init__(
        self,
        store: ReleaseStore,
        *,
        cache_dir: Path | None = None,
        isolated: bool = True,
        read_object=None,
    ):
        self.store = store
        self.cache_dir = cache_dir
        self.isolated = isolated
        self.read_object = read_object
        self._lock = Lock()
        self._active = None
        self._release_id = None

    @property
    def active_release_id(self) -> str | None:
        with self._lock:
            return self._release_id

    def deploy(self, release_id: str, *, image: RuntimeImage, fixture: PredictionFixture) -> dict:
        """Load the approved pair once. A failed rehearsal leaves the active handle intact."""
        import machine_learning_lib as ml

        release = self.store.get(release_id)
        receipt = {
            "release_id": release_id,
            "model_sha256": release.model.sha256,
            "runtime_image": release.runtime_image,
            "fixture_version": fixture.version,
            "tolerance": fixture.tolerance,
        }
        candidate = None
        try:
            data = read_location(
                release.model.uri, root=self.store.root, read_object=self.read_object
            )
            verified = verify_archive(data, trusted_sha256=release.model.sha256)
            image.check(release.runtime_image, verified.read_bytes("environment.lock"))
            candidate = ml.load(verified, isolated=self.isolated, cache_dir=self.cache_dir)
            fixture.check(candidate, receipt)
            receipt["result"] = "passed"
            self.store.record(receipt)
        except Exception as error:
            if candidate is not None:
                candidate.close()
            self.store.record({**receipt, "result": "failed", "error": str(error)})
            raise

        with self._lock:
            previous, self._active = self._active, candidate
            self._release_id = release_id
        if previous is not None:
            previous.close()
        return receipt

    def predict(self, X: pd.DataFrame, *, context: pd.DataFrame | None = None) -> Predictions:
        with self._lock:
            if self._active is None:
                raise RuntimeError("No active release")
            return self._active.predict(X, context=context)

    def close(self) -> None:
        with self._lock:
            current, self._active = self._active, None
            self._release_id = None
        if current is not None:
            current.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
