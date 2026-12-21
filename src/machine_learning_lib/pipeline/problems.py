"""Target semantics shared by Python recipes, YAML validation and model loading."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import ClassVar

from pandas import Series

from ..contracts import Calibrator
from ..types import Capabilities, FitContext, PipelineSpec, validate_numeric_target


@dataclass(frozen=True)
class Problem(ABC):
    """Describe the target independently of the estimator and the pipeline stages."""

    name: ClassVar[str]
    required_output: ClassVar[str]
    target_kind: ClassVar[str]
    label_sources: ClassVar[frozenset[str]] = frozenset({"column"})
    supports_calibration: ClassVar[bool] = False

    @classmethod
    def check_estimator(
        cls, caps: Capabilities, *, calibration: bool | type[Calibrator] = False
    ) -> None:
        fields = caps.fields_for(cls.name)
        if calibration:
            if not cls.supports_calibration:
                raise ValueError(f"Calibration is unsupported for {cls.name}")
            accepts_probability = getattr(calibration, "accepts_probability", False)
            compatible = accepts_probability if "probability" in fields else "score" in fields
            if not compatible:
                raise ValueError("Calibration requires an uncalibrated score estimator")
        elif cls.required_output not in fields:
            raise ValueError(f"{cls.name} requires estimator output {cls.required_output!r}")

    @classmethod
    @abstractmethod
    def from_spec(cls, spec: PipelineSpec) -> "Problem":
        """Recover the target declaration from a managed or saved recipe."""

    @abstractmethod
    def fit_context(self, target: Series, context: FitContext) -> FitContext:
        """Validate the training target and supply class metadata to the estimator."""


def _class_order(classes: Sequence[int | str]) -> tuple[int | str, ...]:
    if isinstance(classes, str):
        raise TypeError("Expected a sequence of classes")
    return tuple(classes)


@dataclass(frozen=True)
class BinaryClassification(Problem):
    """The positive class defaults to 1. Omit classes to infer their order at fit."""

    positive_class: int | str = 1
    classes: Sequence[int | str] = ()

    name = "binary"
    target_kind = "class"
    label_sources = frozenset({"condition", "column"})
    required_output = "probability"
    supports_calibration = True

    def __post_init__(self):
        object.__setattr__(self, "classes", _class_order(self.classes))

    @classmethod
    def from_spec(cls, spec: PipelineSpec) -> "BinaryClassification":
        positive = spec.positive_class if spec.positive_class is not None else 1
        return cls(positive_class=positive, classes=spec.classes)

    def fit_context(self, target: Series, context: FitContext) -> FitContext:
        positive = context.positive_class
        if positive is None:
            positive = self.positive_class
        classes = self.classes or sorted(target.unique().tolist())
        if len(classes) != 2 or set(classes) != set(target) or positive not in classes:
            raise ValueError("Expected two training classes including the positive class")
        # The default 1 matches True. Preserve the actual class type so a
        # threshold produces homogeneous labels that can be written to Parquet.
        positive = classes[classes.index(positive)]
        return replace(
            context,
            positive_class=positive,
            class_mapping={label: i for i, label in enumerate(classes)},
        )


@dataclass(frozen=True)
class MulticlassClassification(Problem):
    """Return one probability column per class in the supplied or inferred order."""

    classes: Sequence[int | str] = ()

    name = "multiclass"
    target_kind = "class"
    required_output = "probabilities"

    def __post_init__(self):
        object.__setattr__(self, "classes", _class_order(self.classes))

    @classmethod
    def from_spec(cls, spec: PipelineSpec) -> "MulticlassClassification":
        if spec.positive_class is not None:
            raise ValueError("Multiclass does not use a positive class")
        return cls(classes=spec.classes)

    def fit_context(self, target: Series, context: FitContext) -> FitContext:
        classes = self.classes or sorted(target.unique().tolist())
        if (
            len(set(classes)) < 3
            or len(classes) != len(set(classes))
            or set(classes) != set(target)
        ):
            raise ValueError(
                "Expected all declared training classes exactly once in the class order"
            )
        if context.positive_class is not None:
            raise ValueError("Multiclass does not use a positive class")
        return replace(context, class_mapping={label: i for i, label in enumerate(classes)})


@dataclass(frozen=True)
class Regression(Problem):
    """Predict a numeric value with optional units and a named target scale."""

    units: str | None = None
    scale: str = "original"

    name = "regression"
    target_kind = "numeric"
    required_output = "value"

    @classmethod
    def from_spec(cls, spec: PipelineSpec) -> "Regression":
        if spec.classes or spec.positive_class is not None:
            raise ValueError("Regression does not use class labels or a positive class")
        return cls(units=spec.units, scale=spec.scale)

    def fit_context(self, target: Series, context: FitContext) -> FitContext:
        if context.class_mapping or context.positive_class is not None:
            raise ValueError("Regression does not use class labels or a positive class")
        validate_numeric_target(target)
        return context


_PROBLEMS = {cls.name: cls for cls in (BinaryClassification, MulticlassClassification, Regression)}


def problem_type(name: str) -> type[Problem]:
    if name not in _PROBLEMS:
        raise ValueError(f"Unknown pipeline problem {name!r}")
    return _PROBLEMS[name]
