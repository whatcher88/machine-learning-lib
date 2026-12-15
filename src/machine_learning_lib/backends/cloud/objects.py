"""Storage interface shared by the submitter, training container and result reader."""

import json
from collections.abc import Iterable
from hashlib import sha256
from typing import Annotated, Protocol

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt

from ...results._tables import canonical
from .request import Record, Sha256, TrainingRequest


class ArtifactStore(Protocol):
    """Bound to a trusted bucket and prefix. All keys are relative to that prefix."""

    def put(self, key: str, data: bytes) -> str:
        """Create once. Return the original revision on identical replay, reject other bytes."""
        ...

    def get(self, key: str, revision: str | None = None) -> bytes: ...
    def keys(self, prefix: str) -> Iterable[str]: ...


class ObjectRef(BaseModel):
    """The protocol chooses the key, never a path supplied by an object."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")
    revision: Annotated[str, Field(min_length=1)]
    sha256: Sha256
    size_bytes: NonNegativeInt

    def read(self, store: ArtifactStore, key: str) -> bytes:
        data = store.get(key, self.revision)
        if len(data) != self.size_bytes or sha256(data).hexdigest() != self.sha256:
            raise ValueError(f"Size or checksum mismatch for {key}")
        return data

    @classmethod
    def write(cls, store: ArtifactStore, key: str, data: bytes):
        ref = cls(
            revision=store.put(key, data), sha256=sha256(data).hexdigest(), size_bytes=len(data)
        )
        ref.read(store, key)
        return ref


class Inputs(Record):
    request: TrainingRequest
    plan: ObjectRef
    snapshot: ObjectRef

    def read_plan(self, store: ArtifactStore) -> dict:
        plan = json.loads(self.plan.read(store, self.request.prefix + "plan.json"))
        self.request.verify(plan)
        if self.snapshot.sha256 != self.request.input_sha256:
            raise ValueError("Input snapshot differs from request")
        return plan


def stage(store: ArtifactStore, request: TrainingRequest, plan: dict, snapshot: bytes) -> Inputs:
    """Publish the immutable request only once the plan and input can be read back."""
    request.verify(plan)
    if sha256(snapshot).hexdigest() != request.input_sha256:
        raise ValueError("Input snapshot differs from validated data")
    prefix = request.prefix
    inputs = Inputs(
        schema_version=1,
        request=request,
        plan=ObjectRef.write(store, prefix + "plan.json", canonical(plan).encode()),
        snapshot=ObjectRef.write(store, prefix + "input.parquet", snapshot),
    )
    ObjectRef.write(store, prefix + "request.json", inputs.model_dump_json().encode())
    return inputs


def read_inputs(store: ArtifactStore, inputs: Inputs) -> tuple[dict, bytes]:
    prefix = inputs.request.prefix
    if Inputs.model_validate_json(store.get(prefix + "request.json")) != inputs:
        raise ValueError("Stored request differs from submitted request")
    return inputs.read_plan(store), inputs.snapshot.read(store, prefix + "input.parquet")
