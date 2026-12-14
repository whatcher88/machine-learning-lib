"""Isolated component parameters and pipeline specifications."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field


class _Parameters(Mapping):
    """Snapshot constructor inputs. Each component receives private nested values."""

    def __init__(self, values):
        self._data = deepcopy(dict(values))

    def __getitem__(self, key):
        return deepcopy(self._data[key])

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)

    def __deepcopy__(self, memo):
        return deepcopy(self._data, memo)


@dataclass(frozen=True)
class ComponentSpec:
    name: str
    parameters: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "parameters", _Parameters(self.parameters))


@dataclass(frozen=True)
class PreprocessorSpec:
    columns: tuple[str, ...]
    steps: tuple[ComponentSpec, ...]


@dataclass(frozen=True)
class PipelineSpec:
    estimator: ComponentSpec
    postprocessors: tuple[ComponentSpec, ...] = ()
    preprocessors: tuple[PreprocessorSpec, ...] = ()
    calibration: ComponentSpec | None = None
    inference_context: tuple[str, ...] = ()
    classes: tuple[int | str, ...] = ()
    positive_class: int | str | None = None
    units: str | None = None
    scale: str = "original"
