"""Storage contract for run results."""

from typing import Protocol

from ..types import ResolvedRequest, RunResult, TaskResult


class ResultStore(Protocol):
    """Project-bound store. Model bytes are opaque to persistence."""

    def persist(
        self,
        run_id: str,
        request: ResolvedRequest,
        result: TaskResult,
        *,
        archive: bytes | None = None,
    ) -> RunResult: ...

    def get_run(self, run_id: str) -> RunResult: ...
    def read_archive(self, run_id: str) -> bytes: ...
