"""Coordinate submitters through the same create-once store as the staged request."""

from collections.abc import Callable
from uuid import uuid4

from pydantic import TypeAdapter

from ....results._tables import canonical, digest
from ..objects import ArtifactStore
from ..request import Identifier
from .dispatch import Dispatch


class ConcurrencyLimit(RuntimeError):
    """The profile has no free training slots, including unresolved submissions."""


class Capacity:
    """Each immutable generation lists just the outstanding dispatches for a profile.

    Competing writes to the next key serialize admission across machines. Count one
    slot per run, even when multiple callers are recovering the same attempt. Each
    create call gets its own token so a rejected call cannot release a racing one.
    """

    def __init__(self, store: ArtifactStore, dispatch: Dispatch):
        self.store = store
        job = dispatch.inputs.request
        self.prefix = f"projects/{job.project_name}/sagemaker/{digest(dispatch.profile_name)}/"
        self.limit = dispatch.profile.max_concurrent_jobs
        self.run_id = job.run_id
        self.token = uuid4().hex

    def _update(self, change: Callable[[dict[str, str]], None]) -> None:
        while True:
            latest = max(self.store.keys(self.prefix), default=None)
            claims = {}
            generation = 0
            if latest:
                generation = int(latest.removeprefix(self.prefix).removesuffix(".json"))
                claims = TypeAdapter(dict[Identifier, Identifier]).validate_json(
                    self.store.get(latest)
                )
            change(claims)
            key = f"{self.prefix}{generation + 1:020d}.json"
            data = canonical(claims).encode()
            try:
                self.store.put(key, data)
                return
            except Exception:
                # Only a competing generation is a reason to retry a failed write.
                if key not in self.store.keys(key):
                    raise
                if self.store.get(key) == data:
                    return

    def reserve(self, terminal: Callable[[str], bool]) -> None:
        def add(claims):
            finished = {run for run in set(claims.values()) - {self.run_id} if terminal(run)}
            for token, run in list(claims.items()):
                if run in finished:
                    del claims[token]
            if len(set(claims.values()) - {self.run_id}) >= self.limit:
                raise ConcurrencyLimit(f"max_concurrent_jobs={self.limit} reached")
            claims[self.token] = self.run_id

        self._update(add)

    def release_rejected(self) -> None:
        def remove(claims):
            claims.pop(self.token, None)

        self._update(remove)
