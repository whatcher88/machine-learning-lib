"""Join the main number of several opened models into one forecast."""

from collections.abc import Mapping
from keyword import iskeyword
from math import isfinite
from os import PathLike
from pathlib import Path
from types import MappingProxyType, TracebackType

import numpy as np
import pandas as pd

from ..data.formulas import FUNCTIONS, parse_formula
from ..types import Predictions, PredictionSchema

# The field that holds the main number of a model. A multiclass model gives its likeliest class.
_MAIN = {"binary": "probability", "regression": "value"}
_RESERVED = frozenset({"value", *FUNCTIONS})


def _read_join(join, names: tuple[str, ...]) -> tuple[str, dict]:
    if join is None:
        if len(names) != 1:
            raise ValueError("A package of several models needs a join")
        return names[0], {}
    if isinstance(join, str):
        return join, {}
    if not isinstance(join, Mapping):
        raise ValueError("Expected a join that is a formula, or a formula with parameters")
    if unknown := sorted(set(join) - {"formula", "parameters"}):
        raise ValueError(f"Expected only formula and parameters in a join, got {unknown}")
    if not isinstance(join.get("formula"), str):
        raise ValueError("A join needs a formula")
    return join["formula"], dict(join.get("parameters") or {})


def _check_name(name: str) -> None:
    if (
        not isinstance(name, str)
        or not name.isidentifier()
        or iskeyword(name)
        or name in _RESERVED
    ):
        raise ValueError(
            f"Rename the model {name!r}. A formula reads a model by its name, so it must be "
            f"one word, and not one of {sorted(_RESERVED)}"
        )


def _check_output(name: str, model) -> None:
    output = getattr(model, "output_schema", None)
    if output is None:
        raise ValueError(f"The model {name!r} is not fitted")
    if output.problem == "multiclass":
        if not all(type(label) in (int, float) for label in output.classes):
            raise ValueError(
                f"The model {name!r} has classes that are not numbers: {list(output.classes)}"
            )
    elif _MAIN.get(output.problem) not in output.fields:
        raise ValueError(f"The model {name!r} gives no {_MAIN.get(output.problem, 'number')}")


class Package:
    """Several models and the formula that joins them, with the predict of one model.

    A model is a fitted pipeline, what load returns, or a reference that load accepts.
    The package opens a reference itself, in its own process unless isolated is false,
    and closes it. The table that predict returns has one column for each model, with
    its main number, and value for the forecast.
    """

    def __init__(
        self,
        *,
        models: Mapping[str, object],
        join: str | Mapping[str, object] | None = None,
        rows_per_part: int = 200_000,
        project=None,
        isolated: bool = True,
        cache_dir: Path | None = None,
    ):
        if type(rows_per_part) is not int or rows_per_part < 1:
            raise ValueError("rows_per_part must be a whole number of 1 or more")
        if not models:
            raise ValueError("A package needs at least one model")
        for name in models:
            _check_name(name)
        source, parameters = _read_join(join, tuple(models))
        for name, number in parameters.items():
            if name in models:
                raise ValueError(f"The parameter {name!r} has the name of a model")
            if type(number) not in (int, float) or not isfinite(number):
                raise ValueError(f"The parameter {name!r} must be a finite number")
        formula = parse_formula(source)
        if unknown := [n for n in formula.names if n not in models and n not in parameters]:
            raise ValueError(
                f"The formula {formula.source!r} reads {unknown}, which is no model of "
                f"{list(models)} and no parameter"
            )
        if unused := [name for name in parameters if name not in formula.names]:
            raise ValueError(f"The formula {formula.source!r} does not use {unused}")
        if not any(name in models for name in formula.names):
            raise ValueError(f"The formula {formula.source!r} uses no model")
        # Everything that needs no model is checked by now, so a typo opens no process.
        self._opened = []
        self._models = {}
        try:
            for name, model in models.items():
                if isinstance(model, (str, PathLike)):
                    from ..api.results import load

                    model = load(model, project=project, isolated=isolated, cache_dir=cache_dir)
                    self._opened.append(model)
                _check_output(name, model)
                self._models[name] = model
        except BaseException:
            self.close()
            raise
        self.formula = formula
        self.parameters = MappingProxyType({k: float(v) for k, v in parameters.items()})
        self._rows_per_part = rows_per_part
        self.output_schema = PredictionSchema("regression", (*models, "value"))

    @property
    def models(self) -> Mapping[str, object]:
        return MappingProxyType(self._models)

    @property
    def inputs(self) -> tuple[str, ...]:
        """The input columns of all the models, each once, in the order first seen."""
        names = (name for model in self._models.values() for name in model.input_schema.names)
        return tuple(dict.fromkeys(names))

    def _number(self, name: str, model, part: pd.DataFrame, context) -> pd.Series:
        given = None
        if fields := list(model.schema["inference_context"]):
            if context is None or not set(fields) <= set(context):
                raise ValueError(f"The model {name!r} needs the context fields {fields}")
            given = context[fields]
        try:
            predictions = model.predict(model.input_schema.select(part), context=given)
        except ValueError as exc:
            raise ValueError(f"The model {name!r} could not forecast these rows: {exc}") from exc
        if not predictions.keys.equals(part.index):
            raise ValueError(f"The model {name!r} did not answer with the rows it was given")
        if model.output_schema.problem == "multiclass":
            number = predictions.probabilities.idxmax(axis=1)
        else:
            number = predictions.fields[_MAIN[model.output_schema.problem]]
        number = number.astype(float)
        if missing := int((~np.isfinite(number)).sum()):
            raise ValueError(f"The model {name!r} gave no number for {missing} rows")
        return number

    def predict(self, X: pd.DataFrame, *, context: pd.DataFrame | None = None) -> Predictions:
        """Ask each model for its number, in parts of rows, and apply the formula."""
        if context is not None and not context.index.equals(X.index):
            raise ValueError("context must have the rows of X in the same order")
        parts = []
        for start in range(0, len(X), self._rows_per_part):
            stop = start + self._rows_per_part
            part = X.iloc[start:stop]
            given = None if context is None else context.iloc[start:stop]
            parts.append(
                pd.DataFrame(
                    {name: self._number(name, m, part, given) for name, m in self._models.items()},
                    index=part.index,
                )
            )
        if parts:
            numbers = pd.concat(parts)
        else:
            numbers = pd.DataFrame(columns=list(self._models), index=X.index, dtype=float)
        value = self.formula.evaluate({**numbers, **self.parameters})
        if missing := int((~np.isfinite(value)).sum()):
            raise ValueError(
                f"The formula {self.formula.source!r} gave no finite value for {missing} rows"
            )
        return Predictions(numbers.assign(value=value))

    def close(self) -> None:
        """Close the models that the package opened. It leaves open the ones it was given."""
        for model in self._opened:
            model.close()

    def __enter__(self):
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ):
        self.close()
