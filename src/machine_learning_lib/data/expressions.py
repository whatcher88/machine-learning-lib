"""A restricted boolean language shared by DuckDB and pandas.

Only identifiers validated against the source schema become SQL identifiers.
The Python parser supplies grouping and precedence. No input is executed.
"""

import ast
import operator
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from functools import reduce

import pandas as pd


def quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


@dataclass(frozen=True)
class Column:
    name: str
    kind: str
    floating: bool = False

    def sql(self) -> str:
        name = quote(self.name)
        # Treat IEEE NaN like pandas missing values, including under NOT.
        return f"NULLIF({name}, 'NaN'::DOUBLE)" if self.floating else name


Scalar = str | int | float | bool | date
_OPERATORS = {
    ast.Eq: ("=", operator.eq), ast.NotEq: ("!=", operator.ne),
    ast.Lt: ("<", operator.lt), ast.LtE: ("<=", operator.le),
    ast.Gt: (">", operator.gt), ast.GtE: (">=", operator.ge),
}


@dataclass(frozen=True)
class Comparison:
    column: Column
    op: type[ast.cmpop]
    values: tuple[Column | Scalar, ...]

    @property
    def columns(self) -> set[str]:
        return {self.column.name, *(v.name for v in self.values if isinstance(v, Column))}

    def to_sql(self) -> tuple[str, list[Scalar]]:
        lhs = self.column.sql()
        if self.op in (ast.Is, ast.IsNot):
            return f"{lhs} IS {'NOT ' if self.op is ast.IsNot else ''}NULL", []
        params = [v for v in self.values if not isinstance(v, Column)]
        if self.op in (ast.In, ast.NotIn):
            placeholders = ", ".join("?" for _ in params)
            op = "IN" if self.op is ast.In else "NOT IN"
            return f"{lhs} {op} ({placeholders})", params
        value = self.values[0]
        rhs = value.sql() if isinstance(value, Column) else "?"
        return f"{lhs} {_OPERATORS[self.op][0]} {rhs}", params

    def evaluate(self, frame: pd.DataFrame) -> pd.Series:
        lhs = frame[self.column.name]
        if self.op in (ast.Is, ast.IsNot):
            result = lhs.isna() if self.op is ast.Is else lhs.notna()
            return result.astype("boolean")

        # pandas comparisons on float/object can turn missing values into False.
        # Restore unknown before applying any NOT, AND or OR.
        missing = lhs.isna()
        if self.op in (ast.In, ast.NotIn):
            result = lhs.isin(self.values)
            if self.op is ast.NotIn:
                result = ~result
        else:
            rhs = self.values[0]
            if isinstance(rhs, Column):
                rhs = frame[rhs.name]
                missing = missing | rhs.isna()
            result = _OPERATORS[self.op][1](lhs, rhs)
        return result.astype("boolean").mask(missing)

    def lower_bound(self, name: str, *, negated: bool = False) -> date | None:
        """Earliest possible date for a simple forward period, if known."""
        if self.column.name != name or not self.values:
            return None
        value = self.values[0]
        if not isinstance(value, date):
            return None
        op = self.op
        if negated:
            op = {ast.Lt: ast.GtE, ast.LtE: ast.Gt, ast.NotEq: ast.Eq,
                  ast.NotIn: ast.In}.get(op)
        if op in (ast.GtE, ast.Eq):
            return value
        if op is ast.Gt:
            return value + timedelta(days=1)
        if op is ast.In:
            return min(self.values)
        return None


@dataclass(frozen=True)
class Boolean:
    op: type[ast.And | ast.Or | ast.Not]
    children: tuple["Condition", ...]

    @property
    def columns(self) -> set[str]:
        return set().union(*(child.columns for child in self.children))

    def to_sql(self) -> tuple[str, list[Scalar]]:
        parts = [child.to_sql() for child in self.children]
        if self.op is ast.Not:
            sql, params = parts[0]
            return f"NOT ({sql})", params
        join = " AND " if self.op is ast.And else " OR "
        sql = join.join(f"({sql})" for sql, _ in parts)
        return sql, [p for _, params in parts for p in params]

    def evaluate(self, frame: pd.DataFrame) -> pd.Series:
        if self.op is ast.Not:
            return ~self.children[0].evaluate(frame)
        combine = operator.and_ if self.op is ast.And else operator.or_
        return reduce(combine, (child.evaluate(frame) for child in self.children))

    def lower_bound(self, name: str, *, negated: bool = False) -> date | None:
        if self.op is ast.Not:
            return self.children[0].lower_bound(name, negated=not negated)
        bounds = [child.lower_bound(name, negated=negated) for child in self.children]
        known = [b for b in bounds if b is not None]
        # NOT swaps AND and OR. A union needs a bound on every alternative.
        if (self.op is ast.And) != negated:
            return max(known, default=None)
        return min(known) if len(known) == len(bounds) else None


Condition = Comparison | Boolean


def _column(node: ast.expr, schema: Mapping[str, str]) -> Column:
    if not isinstance(node, ast.Name) or node.id not in schema:
        raise ValueError(f"Expected a source column, got {ast.unparse(node)!r}")
    kind = schema[node.id]
    if kind in {"TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT",
                "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT", "FLOAT", "DOUBLE"}:
        kind = "number"
    return Column(node.id, kind, schema[node.id] in {"FLOAT", "DOUBLE"})


def _literal(node: ast.expr, column: Column) -> Scalar:
    value = ast.literal_eval(node)
    if column.kind == "DATE" and isinstance(value, str):
        return date.fromisoformat(value)
    if column.kind == "number" and type(value) in (int, float):
        return value
    if column.kind == "VARCHAR" and isinstance(value, str):
        return value
    if column.kind == "BOOLEAN" and isinstance(value, bool):
        return value
    raise ValueError(f"Invalid {column.kind} value for {column.name}: {value!r}")


def _parse(node: ast.expr, schema: Mapping[str, str]) -> Condition:
    if isinstance(node, ast.BoolOp):
        return Boolean(type(node.op), tuple(_parse(v, schema) for v in node.values))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return Boolean(ast.Not, (_parse(node.operand, schema),))
    if isinstance(node, ast.Name) and schema.get(node.id) == "BOOLEAN":
        return Comparison(_column(node, schema), ast.Eq, (True,))
    if not isinstance(node, ast.Compare) or len(node.ops) != 1:
        raise ValueError(f"Expected a comparison, got {ast.unparse(node)!r}")

    column = _column(node.left, schema)
    op, rhs = type(node.ops[0]), node.comparators[0]
    if op in (ast.Is, ast.IsNot):
        if (isinstance(rhs, ast.Constant) and rhs.value is None) or (
            isinstance(rhs, ast.Name) and rhs.id.lower() == "null"
        ):
            return Comparison(column, op, ())
        raise ValueError("Use 'is None' or 'is not None' for null checks")
    if op in (ast.In, ast.NotIn):
        if not isinstance(rhs, (ast.Tuple, ast.List)) or not rhs.elts:
            raise ValueError("Membership requires a nonempty list or tuple of literals")
        return Comparison(column, op, tuple(_literal(v, column) for v in rhs.elts))
    if isinstance(rhs, ast.Name):
        other = _column(rhs, schema)
        if other.kind != column.kind:
            raise ValueError(f"Incompatible columns {column.name} and {other.name}")
        return Comparison(column, op, (other,))
    return Comparison(column, op, (_literal(rhs, column),))


def parse_condition(source: str, schema: Mapping[str, str]) -> Condition:
    """Bind a condition to column names and DuckDB logical type names."""
    return bind_condition(source, schema)[0]


def bind_condition(source: str, schema: Mapping[str, str]) -> tuple[Condition, str]:
    """Parse once, keeping the normalized source for the partition manifest."""
    try:
        node = ast.parse(source.strip(), mode="eval").body
        return _parse(node, schema), ast.unparse(node)
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"Invalid condition {source!r}: {exc}") from exc


@dataclass(frozen=True)
class BoundLabel:
    """A safe SQL projection shared by the stratification audit and the target read."""

    sql: str
    params: list[Scalar]
    columns: set[str]
    alias: str

    def to_sql(self) -> tuple[str, list[Scalar]]:
        return self.sql, self.params


_ARITHMETIC = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}


def bind_label(definition: str, dtype: str, schema: Mapping[str, str]) -> tuple[BoundLabel, str]:
    """Allow a column, the existing predicate grammar, or numeric arithmetic only."""
    params = []
    names = set()

    def numeric(node):
        if isinstance(node, ast.Name):
            column = _column(node, schema)
            if column.kind != "number" and not column.kind.startswith("DECIMAL"):
                raise ValueError(f"Expected numeric column {column.name!r}")
            names.add(column.name)
            return column.sql()
        if isinstance(node, ast.Constant) and type(node.value) in (float, int):
            params.append(node.value)
            return "?"
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return f"(-({numeric(node.operand)}))"
        if isinstance(node, ast.BinOp) and type(node.op) in _ARITHMETIC:
            return f"({numeric(node.left)} {_ARITHMETIC[type(node.op)]} {numeric(node.right)})"
        raise ValueError("Expected numeric columns, constants and +, -, * or /")

    try:
        node = ast.parse(definition.strip(), mode="eval").body
        if dtype == "bool" and not isinstance(node, ast.Name):
            condition = _parse(node, schema)
            sql, params = condition.to_sql()
            names = condition.columns
        elif dtype == "bool":
            column = _column(node, schema)
            if column.kind not in ("BOOLEAN", "number"):
                raise ValueError("Expected boolean or 0/1 column")
            names.add(column.name)
            sql = column.sql()
        else:
            sql = numeric(node)
        if not names:
            raise ValueError("Label must reference a source column")
    except (SyntaxError, ValueError, TypeError) as exc:
        raise ValueError(f"dataset.label.definition = {definition!r}: {exc}") from exc
    alias = "_ml_target"
    reserved = {name.casefold() for name in schema}
    while alias in reserved:
        alias += "_"
    return BoundLabel(sql, params, names, alias), ast.unparse(node)
