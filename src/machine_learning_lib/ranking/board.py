"""Read a leaderboard file that says in blocks how every entry is measured.

A file with a metrics block is of this shape. A file without one is read by LeaderboardSpec.
Nothing here opens the dataset or needs a registry, because the dashboard reads the file too.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, field_validator, model_validator

from .policy import Budget, LeaderboardSpec
from .rules import Range

# The keys that only one of the two shapes of file can have.
_BLOCKS = ("dataset", "segments", "gates")
_NOT_WITH_BLOCKS = ("checks", "compare", "vary")


class _Block(BaseModel):
    model_config = ConfigDict(
        strict=True, frozen=True, extra="forbid", str_strip_whitespace=True, str_min_length=1
    )


def _tuple(value):
    """YAML gives lists, and strict validation takes only tuples."""
    return tuple(value) if isinstance(value, list) else value


class Source(_Block):
    uri: str
    test: str | None = None
    validation: str | None = None


class Label(_Block):
    definition: str
    dtype: Literal["bool", "int", "float"]


class Data(_Block):
    """Where the rows are and what they are. A prepared snapshot needs no key and no label."""

    source: Source
    key: tuple[str, ...] | None = Field(default=None, min_length=1)
    label: Label | None = None

    _lists = field_validator("key", mode="before")(_tuple)


class Metrics(_Block):
    where: str | None = None
    primary: str
    tie_break: tuple[str, ...] = ()
    auxiliary: tuple[str, ...] = ()

    _lists = field_validator("tie_break", "auxiliary", mode="before")(_tuple)

    @property
    def names(self) -> tuple[str, ...]:
        return (self.primary, *self.tie_break, *self.auxiliary)

    @model_validator(mode="after")
    def _check_names(self):
        if repeated := sorted({name for name in self.names if self.names.count(name) > 1}):
            raise ValueError(f"Expected distinct metric names, repeated: {repeated}")
        return self


class Gate(Range):
    """The values of a metric that pass, on all the counted rows or on one segment."""

    model_config = ConfigDict(str_strip_whitespace=True, str_min_length=1)
    metric: str
    segment: str | None = None

    # Replaces the check of Range, to speak of a gate.
    @model_validator(mode="after")
    def _check_ends(self):
        if self.min is None and self.max is None:
            raise ValueError("A gate needs min, max or both")
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError("The min of a gate is above its max")
        return self


class Board(_Block):
    name: str
    version: PositiveInt
    reference: str
    budget: Budget = Budget()
    dataset: Data
    metrics: Metrics
    segments: dict[str, str] = {}
    gates: tuple[Gate, ...] = ()
    tie_within: float | None = Field(default=None, gt=0, lt=1)
    notes: str | None = None

    _lists = field_validator("gates", mode="before")(_tuple)

    @model_validator(mode="after")
    def _check_gates(self):
        seen = set()
        for gate in self.gates:
            if gate.metric not in self.names:
                raise ValueError(f"A gate names a metric that the file lacks: {gate.metric}")
            if gate.segment is not None and gate.segment not in self.segments:
                raise ValueError(f"A gate names a segment that the file lacks: {gate.segment}")
            if (gate.metric, gate.segment) in seen:
                where = f" on {gate.segment}" if gate.segment else ""
                raise ValueError(f"There are two gates for {gate.metric}{where}")
            seen.add((gate.metric, gate.segment))
        return self

    @property
    def names(self) -> tuple[str, ...]:
        """The primary metric, then the tie-breaks, then the auxiliary ones."""
        return self.metrics.names

    @property
    def spec(self) -> LeaderboardSpec:
        """The rules that the ranking reads. A gate of a segment is not one of its checks."""
        return LeaderboardSpec(
            name=self.name,
            version=self.version,
            reference=self.reference,
            budget=self.budget,
            compare="test_rows",
            checks={
                gate.metric: Range(min=gate.min, max=gate.max)
                for gate in self.gates
                if gate.segment is None
            },
            tie_within=self.tie_within,
            notes=self.notes,
        )


def _has_blocks(data) -> bool:
    return isinstance(data, dict) and "metrics" in data


def read_blocks(data: dict) -> Board | None:
    """Parse a file with a metrics block. None for a file of the old shape."""
    if not _has_blocks(data):
        if isinstance(data, dict) and (refused := [key for key in _BLOCKS if key in data]):
            raise ValueError(
                f"A leaderboard file without a metrics block cannot have: {refused}. "
                "Add a metrics block"
            )
        return None
    if refused := [key for key in _NOT_WITH_BLOCKS if key in data]:
        raise ValueError(f"A leaderboard file with a metrics block cannot have: {refused}")
    return Board.model_validate(data)


def leaderboard_spec(data: dict) -> LeaderboardSpec:
    """Read the plain rules of a leaderboard file of either shape."""
    if board := read_blocks(data):
        return board.spec
    return LeaderboardSpec.model_validate(data)
