"""Verify attempt identities supplied by an external scheduler or a trusted import."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RunAssignment:
    run_id: str
    attempt: int
    retry_of: str | None

    def validate(self):
        if type(self.attempt) is not int or self.attempt < 1:
            raise ValueError("Expected a positive attempt number")
        if self.attempt == 1:
            if self.retry_of is not None:
                raise ValueError("The first attempt cannot have a retry_of run ID")
        elif (
            not isinstance(self.retry_of, str)
            or not self.retry_of.strip()
            or self.retry_of == self.run_id
        ):
            raise ValueError("A retry requires a distinct retry_of run ID")

    def check_history(self, db, request_id: str, request_hash: str):
        """A fresh store can start at any attempt. Known history must agree exactly."""
        self.validate()
        row = db.execute(
            "SELECT run_id, request_hash, status, attempt, retry_of FROM runs "
            "WHERE request_id=? ORDER BY attempt DESC LIMIT 1",
            [request_id],
        ).fetchone()
        if not row:
            if (
                self.retry_of
                and db.execute("SELECT 1 FROM runs WHERE run_id=?", [self.retry_of]).fetchone()
            ):
                raise ValueError("Previous attempt belongs to a different request")
            return None
        latest, previous_hash, status, number, parent = row
        if request_hash != previous_hash:
            raise ValueError("Conflicting body for an existing request ID")
        if self == RunAssignment(latest, number, parent):
            return status
        if (
            status != "failed"
            or self.run_id == latest
            or self.retry_of != latest
            or self.attempt != number + 1
        ):
            raise ValueError("Conflicting attempt for an existing request")
        return None
