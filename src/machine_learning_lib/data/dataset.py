"""Load a resolved local Parquet snapshot into the shared batch contracts."""

import json
from dataclasses import dataclass
from datetime import date
from hashlib import file_digest, sha256
from typing import TYPE_CHECKING

import pandas as pd

from ..types import Batch, DatasetSpec, TrainingData, validate_numeric_target
from .expressions import Condition, bind_condition, quote
from .partitions import PartitionManifest, plan_partitions

if TYPE_CHECKING:
    from duckdb import DuckDBPyConnection


@dataclass(frozen=True)
class Dataset:
    batches: dict[str, Batch]
    manifest: PartitionManifest
    snapshot_digest: str

    @property
    def membership_digest(self) -> str:
        data = json.dumps(self.manifest.partitions, sort_keys=True, default=str)
        return sha256(data.encode()).hexdigest()

    def training_data(self) -> TrainingData:
        return TrainingData(
            train=self.batches["train"], validation=self.batches["validation"],
            stopping=self.batches.get("inner_validation"),
            calibration=self.batches.get("calibration"), correction=self.batches.get("correction"),
        )

    def scoring_data(self, split: str) -> Batch:
        if split not in ("validation", "test"):
            raise ValueError(f"Expected validation or test scoring split, got {split!r}")
        return self.batches[split]


_SOURCE = "read_parquet(?, hive_partitioning=false)"


def _projection(columns: tuple[str, ...]) -> str:
    return ", ".join(quote(name) for name in dict.fromkeys(columns))


def _label_columns(spec: DatasetSpec, rules: dict[str, Condition]) -> set[str]:
    if spec.label_column is not None:
        return {spec.label_column}
    return rules["label_condition"].columns


def _bind(spec: DatasetSpec, schema: dict[str, str]) -> tuple[dict[str, Condition], dict[str, str]]:
    for field in ("key", "features", "context", "inference_context", "outcomes"):
        names = getattr(spec, field)
        if len(set(names)) != len(names) or (not names and field in ("key", "features")):
            raise ValueError(f"Invalid dataset.{field}: {names!r}")
        for name in names:
            if name not in schema:
                raise ValueError(f"Unknown dataset.{field} column {name!r}")
    if spec.weight_column is not None and spec.weight_column not in schema:
        raise ValueError(f"Unknown sample weight column {spec.weight_column}")
    if schema.get(spec.time_col) != "DATE":
        raise ValueError(f"Expected DATE column for dataset.time_col {spec.time_col!r}")

    rules = {}
    normalized = {}
    if (spec.label_column is None) == (spec.label_condition is None):
        raise ValueError("Expected exactly one of dataset.label.column or dataset.label.condition")
    expressions = {
        "train_period": spec.train_period, "test_period": spec.test_period,
        **{f"filters[{i}]": value for i, value in enumerate(spec.filters)},
    }
    if spec.label_condition is not None:
        expressions["label_condition"] = spec.label_condition
    elif spec.label_column not in schema:
        raise ValueError(f"Unknown dataset.label.column {spec.label_column!r}")
    else:
        normalized["label_column"] = spec.label_column
    for field, source in expressions.items():
        try:
            rules[field], normalized[field] = bind_condition(source, schema)
        except ValueError as exc:
            raise ValueError(f"dataset.{field}: {exc}") from exc

    # Without an availability declaration, treat every label input as an outcome.
    targets = _label_columns(spec, rules)
    outcomes = set(spec.outcomes) or targets
    if not targets.intersection(outcomes) or (spec.label_column and spec.label_column not in outcomes):
        raise ValueError("Expected an outcome in the label definition")
    protected = outcomes | (set(spec.context) - set(spec.inference_context))
    if spec.weight_column:
        protected.add(spec.weight_column)
    leaked = protected.intersection(spec.features + spec.key + spec.inference_context)
    if leaked:
        raise ValueError(f"Cannot use outcome or evaluation-only columns at inference: {sorted(leaked)}")
    return rules, normalized


def _read(
    db: "DuckDBPyConnection", spec: DatasetSpec, rules: dict[str, Condition],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    filters = [rules[f"filters[{i}]"].to_sql() for i in range(len(spec.filters))]
    keep = " AND ".join(f"({sql})" for sql, _ in filters) or "TRUE"
    train, train_params = rules["train_period"].to_sql()
    test, test_params = rules["test_period"].to_sql()
    params = [p for _, values in filters for p in values] + train_params + test_params
    path = str(spec.uri)

    # The narrow key scan also accounts for filtered and out-of-period rows.
    # Keep predicates alongside their keys, never rely on physical scan order.
    fields = _projection((*spec.key, spec.time_col))
    audit = db.execute(
        f"SELECT {fields}, ({keep}) IS TRUE, ({train}) IS TRUE, ({test}) IS TRUE "
        f"FROM {_SOURCE}", [*params, path],
    ).df(date_as_object=True)
    if audit[list(spec.key)].isna().any().any():
        raise ValueError(f"Found null row key in {spec.key}")
    if audit.duplicated(list(spec.key)).any():
        raise ValueError(f"Found duplicate row keys in {spec.key}")
    if audit[spec.time_col].isna().any():
        raise ValueError(f"Found null time in {spec.time_col}")
    audit.sort_values(list(dict.fromkeys([spec.time_col, *spec.key])), inplace=True)
    audit.set_index(list(spec.key), drop=False, inplace=True)
    flags = audit.iloc[:, -3:].set_axis(["eligible", "pool", "test"], axis=1)
    flags["day"] = audit[spec.time_col]

    weights = (spec.weight_column,) if spec.weight_column else ()
    fields = _projection((*spec.key, *spec.features, *spec.context, *spec.inference_context,
                          *weights, *sorted(_label_columns(spec, rules))))
    query = db.execute(
        f"SELECT {fields} FROM {_SOURCE} WHERE ({keep}) AND (({train}) OR ({test}))",
        [path, *params],
    )
    # DuckDB's default pandas conversion rounds DECIMAL to float. Keep exact operands.
    if any(str(kind).startswith("DECIMAL") for _, kind, *_ in query.description):
        names = [field[0] for field in query.description]
        rows = pd.DataFrame.from_records(query.fetchall(), columns=names)
    else:
        rows = query.df(date_as_object=True)
    rows = rows.set_index(list(spec.key), drop=False)
    expected = flags.index[flags.eligible & (flags.pool | flags.test)]
    if (not rows.index.is_unique or len(rows) != len(expected)
            or not expected.isin(rows.index).all()):
        raise ValueError("Parquet row keys changed between partition and feature reads")
    return flags, rows


def _batches(
    spec: DatasetSpec, rows: pd.DataFrame, rules: dict[str, Condition], manifest: PartitionManifest,
) -> dict[str, Batch]:
    keys = [key for group in manifest.partitions.values() for key in group]
    if spec.label_column is not None:
        target = rows.loc[keys, spec.label_column]
        if spec.label_kind == "numeric":
            validate_numeric_target(target)
        elif target.isna().any():
            raise ValueError("Missing class labels")
    else:
        label = rules["label_condition"]
        target = label.evaluate(rows.loc[keys])
        unknown = int(target.isna().sum())
        if unknown:
            raise ValueError(f"{unknown} unknown labels from {sorted(label.columns)}")
        target = target.astype(int)
    batches = {}
    for role, group in manifest.partitions.items():
        part = rows.loc[list(group)]
        batches[role] = Batch(
            X=part[list(spec.features)], y=target.loc[part.index],
            context=part[list(spec.context)] if spec.context else None,
            sample_weight=part[spec.weight_column] if spec.weight_column else None,
            inference_context=part[list(spec.inference_context)] if spec.inference_context else None,
        )
    return batches


def load_dataset(
    spec: DatasetSpec, *, outcomes_through: date | None = None, gap_days: int = 0,
    calibration_days: int = 0, correction_days: int = 0, inner_validation_days: int = 0,
) -> Dataset:
    """Plan and load a resolved training dataset.

    Supply the inclusive outcome watermark when known. Otherwise the snapshot
    must already carry observed outcomes for all test dates. The final feature
    date need not be the final outcome date.
    """
    if spec.source != "parquet":
        raise ValueError(f"Unsupported dataset.source {spec.source!r}")
    if spec.split_method != "time_based":
        raise ValueError(f"Unsupported dataset.split_method {spec.split_method!r}")
    if not spec.uri.is_file():
        raise FileNotFoundError(spec.uri)

    if spec.outcomes_through is not None:
        declared = date.fromisoformat(spec.outcomes_through)
        outcomes_through = declared if outcomes_through is None else min(declared, outcomes_through)
    import duckdb

    with spec.uri.open("rb") as stream:
        snapshot_digest = file_digest(stream, "sha256").hexdigest()

    with duckdb.connect() as db:
        description = db.execute(f"SELECT * FROM {_SOURCE} LIMIT 0", [str(spec.uri)]).description
        schema = {name: str(kind) for name, kind, *_ in description}
        rules, normalized = _bind(spec, schema)
        flags, rows = _read(db, spec, rules)

    manifest = plan_partitions(
        flags,
        validation_start=date.fromisoformat(spec.validation_start),
        test_start=rules["test_period"].lower_bound(spec.time_col),
        horizon_days=spec.horizon_days, gap_days=gap_days, correction_days=correction_days,
        calibration_days=calibration_days, inner_validation_days=inner_validation_days,
        outcomes_through=outcomes_through, expressions=normalized,
    )
    return Dataset(_batches(spec, rows, rules, manifest), manifest, snapshot_digest)
