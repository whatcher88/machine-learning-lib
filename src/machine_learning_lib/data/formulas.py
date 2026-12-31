"""Join formulas: arithmetic on named columns, read as text and never run as code.

The Python parser supplies grouping and precedence, as for conditions. Only the
pieces listed here are accepted, and numpy works the checked tree out.
"""

import ast
import operator
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import reduce

import numpy as np
import pandas as pd

_ARITHMETIC = {
    ast.Add: operator.add, ast.Sub: operator.sub,
    ast.Mult: operator.mul, ast.Div: operator.truediv,
}
_COMPARISONS = {
    ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt,
    ast.GtE: operator.ge, ast.Eq: operator.eq, ast.NotEq: operator.ne,
}
_FOLDS = {"min": np.minimum, "max": np.maximum}
FUNCTIONS = frozenset({*_FOLDS, "where"})


def _is_condition(node: ast.expr) -> bool:
    return (
        isinstance(node, ast.Compare)
        and len(node.ops) == 1
        and type(node.ops[0]) in _COMPARISONS
    )


def _check(node: ast.expr, names: set[str]) -> None:
    """Accept a number: a name, a constant, arithmetic, or one of the three functions."""
    if isinstance(node, ast.Name) and node.id not in FUNCTIONS:
        names.add(node.id)
    elif isinstance(node, ast.Constant) and type(node.value) in (int, float):
        pass
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        _check(node.operand, names)
    elif isinstance(node, ast.BinOp) and type(node.op) in _ARITHMETIC:
        _check(node.left, names)
        _check(node.right, names)
    elif (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in FUNCTIONS
        and not node.keywords
    ):
        numbers = node.args
        if node.func.id == "where":
            if len(node.args) != 3 or not _is_condition(node.args[0]):
                raise ValueError("where needs one comparison and two values")
            condition, *numbers = node.args
            numbers = [condition.left, condition.comparators[0], *numbers]
        elif len(node.args) < 2:
            raise ValueError(f"{node.func.id} needs two or more values")
        for item in numbers:
            _check(item, names)
    else:
        raise ValueError(
            f"{ast.unparse(node)!r} is not a name, a number, + - * /, min, max or where"
        )


def _work_out(node: ast.expr, values: Mapping[str, np.ndarray | float]):
    if isinstance(node, ast.Name):
        return values[node.id]
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.UnaryOp):
        return -_work_out(node.operand, values)
    if isinstance(node, ast.BinOp):
        return _ARITHMETIC[type(node.op)](
            _work_out(node.left, values), _work_out(node.right, values)
        )
    if isinstance(node, ast.Compare):
        return _COMPARISONS[type(node.ops[0])](
            _work_out(node.left, values), _work_out(node.comparators[0], values)
        )
    items = [_work_out(item, values) for item in node.args]
    if node.func.id == "where":
        return np.where(*items)
    return reduce(_FOLDS[node.func.id], items)


@dataclass(frozen=True)
class Formula:
    """A checked formula. Its names are the columns and the numbers it reads."""

    source: str
    names: tuple[str, ...]
    tree: ast.expr = field(repr=False, compare=False)

    def evaluate(self, values: Mapping[str, pd.Series | int | float]) -> pd.Series:
        """Work the formula out on columns with the same rows, and on plain numbers."""
        if missing := [name for name in self.names if name not in values]:
            raise ValueError(f"The formula {self.source!r} has no value for {missing}")
        columns = [values[name] for name in self.names if isinstance(values[name], pd.Series)]
        if not columns:
            raise ValueError(f"The formula {self.source!r} needs at least one column")
        index = columns[0].index
        if not all(column.index.equals(index) for column in columns):
            raise ValueError("Expected columns with the same rows in the same order")
        numbers = {
            name: np.asarray(values[name], dtype=float)
            if isinstance(values[name], pd.Series)
            else float(values[name])
            for name in self.names
        }
        # A division by zero gives a value that is not finite. The caller decides what that means.
        with np.errstate(all="ignore"):
            result = np.asarray(_work_out(self.tree, numbers), dtype=float)
        return pd.Series(np.broadcast_to(result, len(index)).copy(), index=index)


def parse_formula(source: str) -> Formula:
    """Read a formula, or say which piece of it is not accepted."""
    names: set[str] = set()
    try:
        tree = ast.parse(source.strip(), mode="eval").body
        _check(tree, names)
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"Invalid formula {source!r}: {exc}") from exc
    return Formula(ast.unparse(tree), tuple(sorted(names)), tree)
