"""Interfaces for reading and writing model artifacts."""

from collections.abc import Mapping
from typing import Protocol


class ModelWriter(Protocol):
    def write_bytes(self, name: str, data: bytes) -> None: ...


class ModelReader(Protocol):
    def read_bytes(self, name: str) -> bytes: ...


class VerifiedArchive(ModelReader, Protocol):
    """Bundle supplies this view only after checking trust and member integrity."""

    @property
    def sha256(self) -> str: ...

    @property
    def manifest(self) -> Mapping[str, object]: ...

    @property
    def data(self) -> bytes: ...
