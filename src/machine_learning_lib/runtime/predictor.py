"""Bound prediction handles for compatible services and isolated local workers."""

import subprocess
import tempfile
import threading
import weakref
from multiprocessing import Pipe
from pathlib import Path
from types import TracebackType

from pandas import DataFrame

from ..artifacts import ConsumerWheel, read_wheel
from ..artifacts.archive import _VerifiedArchive
from ..pipeline import load_pipeline
from ..registry import Registry
from ..types import FeatureSchema, Predictions, PredictionSchema, VerifiedArchive
from .environment import prepare_environment
from .lock import assert_runtime


def _consumer(archive: VerifiedArchive) -> ConsumerWheel | None:
    descriptor = archive.manifest["wheel"]
    if descriptor is None:
        return None
    path = descriptor["path"]
    return read_wheel(Path(path).name, archive.read_bytes(path), descriptor["package"])


class Predictor:
    """The same schema and keyed prediction contract in either loading mode."""

    input_schema: FeatureSchema
    output_schema: PredictionSchema

    def __init__(self, model):
        self._model = model
        self.input_schema = model.input_schema
        self.output_schema = model.output_schema
        self.schema = model.schema

    @property
    def problem(self) -> str:
        return self.output_schema.problem

    @property
    def closed(self) -> bool:
        return self._model is None

    def close(self) -> None:
        self._model = None

    def __enter__(self):
        if self.closed:
            raise RuntimeError("Predictor is closed")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ):
        self.close()

    def predict(self, X: DataFrame, *, context: DataFrame | None = None) -> Predictions:
        if self.closed:
            raise RuntimeError("Predictor is closed")
        return self._model.predict(X, context=context)

    def predict_all(self, X: DataFrame, *, context: DataFrame | None = None) -> Predictions:
        return self.predict(X, context=context)

    def predict_proba(self, X: DataFrame, *, context: DataFrame | None = None):
        if self.problem not in ("binary", "multiclass"):
            raise ValueError("This model does not produce class probabilities")
        result = self.predict(X, context=context)
        return result.probability if self.problem == "binary" else result.probabilities


def _stop(channel, process, work):
    channel.close()  # EOF ends the normal worker loop.
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
    finally:
        work.cleanup()


class IsolatedPredictor(Predictor):
    """One private interpreter process per handle, sharing only the prepared environment."""

    def __init__(self, archive: VerifiedArchive, python: Path):
        self.interpreter = python
        self._mutex = threading.Lock()
        self._work = tempfile.TemporaryDirectory(prefix="ml-inference-")
        self._log = Path(self._work.name) / "worker.log"
        self._channel, child = Pipe()
        try:
            with child, self._log.open("wb") as log:
                self._process = subprocess.Popen(
                    [
                        str(python),
                        "-I",
                        "-B",
                        "-m",
                        "machine_learning_lib.runtime.worker",
                        str(child.fileno()),
                    ],
                    pass_fds=(child.fileno(),),
                    cwd=self._work.name,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=log,
                )
        except BaseException:
            self._channel.close()
            self._work.cleanup()
            raise
        self._cleanup = weakref.finalize(self, _stop, self._channel, self._process, self._work)
        try:
            self.input_schema, self.output_schema, self.schema = self._exchange(
                (archive.data, archive.sha256)
            )
        except BaseException:
            self.close()
            raise

    @property
    def closed(self) -> bool:
        return not self._cleanup.alive

    def close(self) -> None:
        with self._mutex:
            self._cleanup()

    def _exchange(self, request):
        # A dedicated inherited pipe keeps native libraries and project stdout out of the protocol.
        with self._mutex:
            if self.closed:
                raise RuntimeError("Predictor is closed")
            try:
                self._channel.send(request)
                status, value = self._channel.recv()
            except (OSError, EOFError) as exc:
                detail = self._log.read_text(encoding="utf-8", errors="replace")[-2000:]
                self._cleanup()
                raise RuntimeError(
                    f"Isolated prediction worker exited unexpectedly. {detail}"
                ) from exc
        if status != "ok":
            exception = {"ValueError": ValueError, "TypeError": TypeError}.get(status, RuntimeError)
            raise exception(f"Isolated worker {status}: {value}")
        return value

    def predict(self, X: DataFrame, *, context: DataFrame | None = None) -> Predictions:
        # The worker may run an older library, so choose the columns here.
        return self._exchange((self.input_schema.select(X), context))


def load_verified(
    archive: VerifiedArchive,
    *,
    isolated: bool = False,
    cache_dir: Path | None = None,
) -> Predictor:
    """Load only after trusted digest verification. Default mode never installs packages."""
    if not isinstance(archive, _VerifiedArchive):
        raise TypeError("Expected a verified archive")
    lock = archive.read_bytes("environment.lock")
    wheel = _consumer(archive)
    if isolated:
        python = prepare_environment(lock, wheel, cache_dir=cache_dir)
        return IsolatedPredictor(archive, python)
    assert_runtime(lock, wheel)
    registry = Registry(archive.manifest["components_package"])
    return Predictor(load_pipeline(archive, registry=registry))
