"""Load a verified archive once, then serve predictions over a local inherited pipe."""

import sys
from multiprocessing.connection import Connection

from ..artifacts import verify_archive
from .predictor import load_verified


def serve(channel: Connection) -> None:
    data, digest = channel.recv()
    try:
        archive = verify_archive(data, trusted_sha256=digest)
        predictor = load_verified(archive)
    except Exception as exc:  # noqa: BLE001 - communicate initialization errors to the parent
        channel.send((type(exc).__name__, str(exc)))
        return
    with predictor:
        channel.send(("ok", (predictor.input_schema, predictor.output_schema, predictor.schema)))
        while True:
            try:
                X, context = channel.recv()
            except EOFError:
                return
            try:
                result = predictor.predict(X, context=context)
            except Exception as exc:  # noqa: BLE001 - custom component errors cross this boundary
                channel.send((type(exc).__name__, str(exc)))
            else:
                channel.send(("ok", result))


if __name__ == "__main__":
    with Connection(int(sys.argv[1])) as pipe:
        serve(pipe)
