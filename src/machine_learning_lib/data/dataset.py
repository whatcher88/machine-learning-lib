"""Bind a typed snapshot once and construct aligned training and scoring batches."""

import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date
from hashlib import sha256
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from ..config._resolve import dataset_spec, validate_source
from ..config._schema import DatasetConfig
from ..registry import Registry
from ..types import Batch, DatasetSpec, TrainingData, validate_numeric_target
from .expressions import BoundLabel, Condition, bind_condition, bind_label, quote
from .folds import FoldManifest, plan_folds
from .partitions import PartitionManifest, plan_partitions
from .sources import Snapshot, open_snapshot


@dataclass(frozen=True)
class Dataset:
    batches: dict[str, Batch]
    manifest: PartitionManifest
    snapshot_digest: str

    @property
    def membership_digest(self) -> str:
        data = json.dumps(self.manifest.partitions, sort_keys=True, default=str)
        return sha256(data.encode()).hexdigest()

    @property
    def train(self) -> Batch:
        if "train" not in self.batches:
            raise ValueError("Training rows were not loaded")
        return self.batches["train"]

    @property
    def validation(self) -> Batch:
        return self.scoring_data("validation")

    @property
    def test(self) -> Batch:
        return self.scoring_data("test")

    def training_data(self) -> TrainingData:
        if "train" not in self.batches:
            raise ValueError(
                "A partial or scoring-only dataset has no complete training data"
            )
        return TrainingData(
            train=self.batches["train"],
            validation=self.batches.get("validation"),
            stopping=self.batches.get("inner_validation"),
            calibration=self.batches.get("calibration"),
            correction=self.batches.get("correction"),
        )

    def scoring_data(self, split: str) -> Batch:
        if split not in ("validation", "test"):
            raise ValueError(
                f"Expected validation or test scoring split, got {split!r}"
            )
        if split not in self.batches:
            raise ValueError(f"Scoring split {split!r} was not loaded")
        return self.batches[split]


@dataclass(frozen=True)
class FoldDataset:
    folds: tuple[TrainingData, ...]
    test: Batch | None
    manifest: FoldManifest
    snapshot_digest: str

    @property
    def membership_digest(self) -> str:
        membership = [
            self.manifest.partitions,
            *(f.partitions for f in self.manifest.folds),
        ]
        return sha256(
            json.dumps(membership, sort_keys=True, default=str).encode()
        ).hexdigest()

    def scoring_data(self, split: str) -> Batch:
        if split != "test":
            raise ValueError("Each fold owns its validation batch")
        if self.test is None:
            raise ValueError("No test partition defined")
        return self.test


def _projection(columns) -> str:
    return ", ".join(quote(name) for name in dict.fromkeys(columns) if name is not None)


def _label_columns(
    spec: DatasetSpec, rules: dict[str, Condition | BoundLabel]
) -> set[str]:
    if spec.label_column is not None:
        return {spec.label_column}
    return rules[
        "label_definition" if spec.label_definition else "label_condition"
    ].columns


def _bind(
    spec: DatasetSpec,
    schema: dict[str, str],
    train_filters: tuple[str, ...],
    scoring: bool,
) -> tuple[dict[str, Condition | BoundLabel], dict[str, str]]:
    for field in ("key", "features", "context", "inference_context", "outcomes"):
        names = getattr(spec, field)
        if len(set(names)) != len(names) or (
            not names and field in ("key", "features")
        ):
            raise ValueError(f"Invalid dataset.{field}: {names!r}")
        for name in names:
            if name not in schema:
                raise ValueError(f"Unknown dataset.{field} column {name!r}")
    for field in (
        "weight_column",
        "scoring_weight_column",
        "group_column",
        "label_column",
    ):
        if field == "weight_column" and scoring:
            continue
        name = getattr(spec, field)
        if name is not None and name not in schema:
            setting = {
                "weight_column": "trainer.weight_by",
                "scoring_weight_column": "evaluation.weight_by",
                "group_column": "dataset.split.group_column",
                "label_column": "dataset.label.column",
            }[field]
            raise ValueError(f"Unknown {setting} column {name!r}")
    for field in ("time_col", "availability_column"):
        name = getattr(spec, field)
        if name is not None and schema.get(name) != "DATE":
            raise ValueError(f"Expected DATE column for dataset.{field} {name!r}")

    rules = {}
    normalized = {}
    if (
        sum(
            x is not None
            for x in (spec.label_column, spec.label_condition, spec.label_definition)
        )
        != 1
    ):
        raise ValueError("Expected exactly one dataset label definition")
    expressions = {
        "train_period": spec.train_period,
        "test_period": spec.test_period,
        **{f"filters[{i}]": value for i, value in enumerate(spec.filters)},
        **{f"train_filters[{i}]": value for i, value in enumerate(train_filters)},
        **{f"eval_filters[{i}]": value for i, value in enumerate(spec.eval_filters)},
    }
    if spec.validation_condition:
        expressions["validation_condition"] = spec.validation_condition
    if spec.label_definition is not None:
        if spec.label_dtype not in ("bool", "int", "float"):
            raise ValueError("Expected dataset.label.dtype to be bool, int or float")
        rules["label_definition"], normalized["label_definition"] = bind_label(
            spec.label_definition, spec.label_dtype, schema
        )
        normalized["label_dtype"] = spec.label_dtype
    elif spec.label_condition is not None:
        expressions["label_condition"] = spec.label_condition
    else:
        normalized["label_column"] = spec.label_column
    for field, source in expressions.items():
        if source is None:
            continue
        try:
            rules[field], normalized[field] = bind_condition(source, schema)
        except ValueError as exc:
            setting = {
                "train_period": "source.train",
                "test_period": "source.test",
                "validation_condition": "source.validation"
                if spec.split_method == "source"
                else "split.validation_condition",
            }.get(field, field)
            raise ValueError(f"dataset.{setting}: {exc}") from exc

    targets = _label_columns(spec, rules)
    if spec.label_definition is not None:
        # A compound definition may reuse known inputs such as current stock.
        # A direct target column is never a valid feature.
        outcomes = set(spec.outcomes)
        if normalized["label_definition"] in targets:
            outcomes.update(targets)
    else:
        # Keep the original protection policy when replaying legacy labels.
        outcomes = set(spec.outcomes) or targets
        if not targets.intersection(outcomes):
            raise ValueError("Expected an outcome in the label definition")
    protected = outcomes | (set(spec.context) - set(spec.inference_context))
    protected.update(
        {spec.weight_column, spec.scoring_weight_column, spec.availability_column}
    )
    leaked = protected.intersection(spec.features + spec.key + spec.inference_context)
    if leaked:
        raise ValueError(
            f"Cannot use outcome or evaluation-only columns at inference: {sorted(leaked)}"
        )
    return rules, normalized


def _selections(spec, rules):
    """Leave unassigned rows for training only when source.train is implicit."""
    test = rules["test_period"].to_sql() if spec.test_period else ("FALSE", [])
    if spec.train_period:
        train = rules["train_period"].to_sql()
    else:
        sql, params = test
        if spec.split_method == "source":
            validation, args = rules["validation_condition"].to_sql()
            sql, params = f"({sql}) OR ({validation})", params + args
        train = (f"({sql}) IS NOT TRUE", params)
    return train, test


def _audit(
    source: Snapshot,
    spec: DatasetSpec,
    rules: dict[str, Condition | BoundLabel],
    *,
    stratify: bool,
) -> pd.DataFrame:
    filters = [rules[f"filters[{i}]"].to_sql() for i in range(len(spec.filters))]
    keep = " AND ".join(f"({sql})" for sql, _ in filters) or "TRUE"
    (train, train_params), (test, test_params) = _selections(spec, rules)
    train_args = [p for _, values in filters for p in values] + train_params

    # Read only the audit columns for rows outside the requested population.
    fields = _projection(
        (*spec.key, spec.time_col, spec.availability_column, spec.group_column)
    )
    predicates = {"eligible": keep, "train": train, "test": test}
    audit_args = train_args + test_params
    if spec.validation_condition:
        # The true preassigned cutoff can be earlier than its first eligible row.
        predicate, values = rules["validation_condition"].to_sql()
        predicates["validation"] = predicate
        audit_args.extend(values)
    expressions = ", ".join(f"({sql}) IS TRUE" for sql in predicates.values())
    names = list(predicates)
    if stratify:
        # Only eligible training rows can supply labels for split selection.
        label, params = (
            (quote(spec.label_column), [])
            if spec.label_column
            else rules[
                "label_definition" if spec.label_definition else "label_condition"
            ].to_sql()
        )
        expressions += f", CASE WHEN ({keep}) AND ({train}) THEN ({label}) END"
        audit_args.extend(train_args + params)
        names.append("target")
    audit = source.read(f"{fields}, {expressions}", field_args=audit_args)
    if audit[list(spec.key)].isna().any().any():
        raise ValueError(f"Found null row key in {spec.key}")
    if audit.duplicated(list(spec.key)).any():
        raise ValueError(f"Found duplicate row keys in {spec.key}")
    if spec.time_col and audit[spec.time_col].isna().any():
        raise ValueError(f"Found null time in {spec.time_col}")
    order = [*spec.key]
    if spec.time_col and spec.time_col not in order:
        order.insert(0, spec.time_col)
    audit.sort_values(order, inplace=True)
    audit.set_index(list(spec.key), drop=False, inplace=True)
    flags = audit.iloc[:, -len(names) :].set_axis(names, axis=1)
    if spec.split_method == "source":
        overlap = flags.eligible & flags.validation & (flags.train | flags.test)
        if overlap.any():
            raise ValueError("dataset.source.validation overlaps train or test")
    if spec.time_col:
        flags["day"] = audit[spec.time_col]
    if spec.availability_column:
        flags["available"] = audit[spec.availability_column]
    if spec.group_column:
        flags["group"] = audit[spec.group_column]
    return flags


def _read_rows(
    source: Snapshot,
    spec: DatasetSpec,
    rules: dict[str, Condition | BoundLabel],
    flags: pd.DataFrame,
    manifest: PartitionManifest | FoldManifest,
    selected: frozenset[str] | None,
) -> pd.DataFrame:
    needed = set() if spec.label_definition else _label_columns(spec, rules).copy()
    for name, condition in rules.items():
        if name.startswith(("eval_filters[", "train_filters[")):
            needed.update(condition.columns)
    fields = _projection(
        (
            *spec.key,
            *spec.features,
            *spec.context,
            *spec.inference_context,
            spec.weight_column if selected is None or "train" in selected else None,
            spec.scoring_weight_column,
            *sorted(needed),
        )
    )
    filters = [rules[f"filters[{i}]"].to_sql() for i in range(len(spec.filters))]
    keep = " AND ".join(f"({sql})" for sql, _ in filters) or "TRUE"
    args = [p for _, values in filters for p in values]
    (train, train_params), (test, test_params) = _selections(spec, rules)
    population = flags.train | flags.test
    where = f"({train}) OR ({test})"
    args.extend(train_params + test_params)
    if spec.split_method == "source" and not isinstance(manifest, FoldManifest):
        validation, params = rules["validation_condition"].to_sql()
        where += f" OR ({validation})"
        args.extend(params)
        population = population | flags.validation
    where = f"({keep}) AND ({where})"
    expected = flags.index[flags.eligible & population]
    if selected is not None:
        # One feature read for the union of all requested partitions.
        wanted = [key for group in manifest.partitions.values() for key in group]
        expected = expected[expected.isin(wanted)]
        source.db.register("_ml_selected", expected.to_frame(index=False))
        keys = _projection(spec.key)
        where += f" AND ({keys}) IN (SELECT {keys} FROM _ml_selected)"
    field_args = []
    if spec.label_definition:
        label = rules["label_definition"]
        sql, field_args = label.to_sql()
        fields += f", {sql} AS {quote(label.alias)}"
    rows = source.read(
        fields, field_args=field_args, where=where, where_args=args
    ).set_index(list(spec.key), drop=False)
    if (
        not rows.index.is_unique
        or len(rows) != len(expected)
        or not expected.isin(rows.index).all()
    ):
        raise ValueError("Source row keys changed between partition and feature reads")
    return rows


def _weights(part: pd.DataFrame, name: str | None) -> pd.Series | None:
    if not name:
        return None
    values = part[name]
    if (
        values.dtype.kind not in "iuf"
        or values.isna().any()
        or not np.isfinite(values).all()
        or (values < 0).any()
        or not (values > 0).any()
    ):
        raise ValueError(
            f"Expected finite nonnegative weights with a positive total in {name}"
        )
    return values


def _typed_target(values: pd.Series, dtype: str) -> pd.Series:
    if values.isna().any():
        raise ValueError("Missing values in dataset.label.definition")
    if dtype == "bool":
        if not values.isin([True, False]).all():
            raise ValueError("Expected bool label or values 0 and 1")
        return values.astype(bool)
    validate_numeric_target(values)
    if dtype == "int":
        if ((values % 1 != 0) | (values < -(2**63)) | (values >= 2**63)).any():
            raise ValueError("Expected whole numbers in the int64 range for int label")
        return values.astype("int64")
    return values.astype("float64")


def _batches(
    spec: DatasetSpec,
    rows: pd.DataFrame,
    rules: dict[str, Condition | BoundLabel],
    manifest: PartitionManifest | FoldManifest,
) -> dict[str, Batch]:
    keys = [key for group in manifest.partitions.values() for key in group]
    if spec.label_definition is not None:
        values = rows.loc[keys, rules["label_definition"].alias].rename(
            spec.label_definition
        )
        target = _typed_target(values, spec.label_dtype)
    elif spec.label_column is not None:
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
    train_inputs = {
        col
        for name, rule in rules.items()
        if name.startswith("train_filters[")
        for col in rule.columns
    }
    extra = sorted(train_inputs.difference(spec.features, spec.context))
    for role, group in manifest.partitions.items():
        part = rows.loc[list(group)]
        context = [*spec.context, *extra] if role == "train" else list(spec.context)
        weight_column = None
        if role in ("validation", "test"):
            for i in range(len(spec.eval_filters)):
                part = part.loc[
                    rules[f"eval_filters[{i}]"].evaluate(part).fillna(False)
                ]
            if part.empty:
                raise ValueError(f"Empty {role} partition after evaluation filters")
            weight_column = spec.scoring_weight_column
        elif role in ("train", "inner_validation"):
            weight_column = spec.weight_column
        batches[role] = Batch(
            X=part[list(spec.features)],
            y=target.loc[part.index],
            context=part[context] if context else None,
            sample_weight=_weights(part, weight_column),
            inference_context=part[list(spec.inference_context)]
            if spec.inference_context
            else None,
        )
    return batches


Partition = Literal["train", "validation", "test"]
Selection = Partition | list[Partition] | tuple[Partition, ...]


def _requested_partitions(value: Selection | None) -> frozenset[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        value = [value]
    if (
        not isinstance(value, (tuple, list))
        or not value
        or any(p not in ("train", "validation", "test") for p in value)
    ):
        raise ValueError("Choose one or more partitions: train, validation or test")
    if len(set(value)) != len(value):
        raise ValueError("Choose distinct partitions")
    return frozenset(value)


def load_dataset(
    spec: DatasetConfig | DatasetSpec | str | Path,
    *,
    partitions: Selection | None = None,
    registry: Registry | None = None,
    frame: pd.DataFrame | None = None,
    replay: PartitionManifest | Mapping | None = None,
    score_only: str | None = None,
    train_filters: tuple[str, ...] = (),
    outcomes_through: date | None = None,
    gap_days: int = 0,
    calibration_days: int = 0,
    correction_days: int = 0,
    inner_validation_days: int = 0,
    cv: Mapping | None = None,
) -> Dataset | FoldDataset:
    """Read a local snapshot, assign partitions and freeze its ordered source keys.

    Pass a DatasetConfig, YAML path or resolved project specification. By
    default, load all defined partitions. A name such as partitions="test"
    or a list such as partitions=["train", "validation"] selects a subset.
    All three forms return a Dataset with named batches and a manifest.
    Access data.train.X for a feature DataFrame and data.train.y for labels.
    Python sources can hold a DataFrame in Source(rows=...). Project sources
    use the same registry as their project. A persisted partition manifest
    can be supplied to replay a holdout without drawing it again. For a frozen
    model, score_only="test" or "validation" skips training batches and fit-only
    columns. Random validation requires the eligible training rows or frozen keys.
    Columns used only by train_filters travel in training context so the trainer
    can select estimator rows after the preprocessor has seen the full fold.
    With cv, the task defines the folds and shares one frozen test batch.
    """
    if score_only not in (None, "test", "validation"):
        raise ValueError("score_only must be 'test' or 'validation'")
    if partitions is not None and score_only is not None:
        raise ValueError("Pass partitions only once")
    selected = _requested_partitions(
        partitions if partitions is not None else score_only
    )
    if isinstance(spec, (str, Path)):
        spec = DatasetConfig.from_yaml(spec)
    if isinstance(spec, DatasetConfig):
        validate_source(spec.source)
        if spec.source.rows is not None:
            if frame is not None:
                raise ValueError("Pass the DataFrame once in Source(rows=...)")
            frame = spec.source.rows
        spec = dataset_spec(Path.cwd(), spec)
    scoring = selected is not None and selected <= {"test", "validation"}
    if selected is not None and not selected.intersection({"validation", "test"}):
        spec = replace(spec, scoring_weight_column=None, eval_filters=())
    if cv is not None:
        if selected is not None or replay is not None:
            raise ValueError("Fold planning cannot replay a single holdout")
        if spec.split_method != "source":
            spec = replace(spec, validation_condition=None)
        gap_days = max(gap_days, cv.get("gap_days", 0))
        if (
            cv["splitter"] == "stratified"
            and not spec.label_condition
            and spec.label_kind != "class"
        ):
            raise ValueError("Stratified folds require a classification target")
    if spec.outcomes_through is not None:
        declared = date.fromisoformat(spec.outcomes_through)
        outcomes_through = (
            declared if outcomes_through is None else min(declared, outcomes_through)
        )

    with open_snapshot(spec, registry or Registry(), frame) as source:
        test_only = selected == {"test"}
        if test_only:
            spec = replace(spec, group_column=None)
            if spec.split_method != "source":
                spec = replace(spec, validation_condition=None)
        rules, normalized = _bind(
            spec, source.schema(), () if scoring else train_filters, scoring
        )
        stratify = (
            not test_only
            # A fit-only manifest has no validation keys. Recompute the
            # seeded draw in this case and verify the resulting fit keys.
            and (
                replay is None
                or (
                    selected is not None
                    and "train" in selected
                    and "validation" not in selected
                )
            )
            and (spec.stratify or spec.split_method == "stratified")
        )
        if cv is not None:
            stratify = cv["splitter"] == "stratified"
        if stratify and spec.label_definition and spec.label_kind != "class":
            raise ValueError("Stratification requires a classification target")
        flags = _audit(source, spec, rules, stratify=stratify)
        policy = {
            "split_seed": spec.split_seed,
            "has_test": spec.test_period is not None,
            "test_start": rules["test_period"].lower_bound(spec.time_col)
            if spec.time_col and spec.test_period
            else None,
            "horizon_days": spec.horizon_days,
            "gap_days": gap_days,
            "correction_days": correction_days,
            "calibration_days": calibration_days,
            "inner_validation_days": inner_validation_days,
            "outcomes_through": outcomes_through,
            "expressions": normalized,
        }
        if cv is not None:
            manifest = plan_folds(
                flags, folds=cv["folds"], splitter=cv["splitter"], **policy
            )
        else:
            manifest = plan_partitions(
                flags,
                split_method=spec.split_method,
                validation_size=spec.validation_size,
                stratify=spec.stratify,
                replay=replay,
                selected=selected,
                validation_start=date.fromisoformat(spec.validation_start)
                if spec.validation_start
                else None,
                **policy,
            )
        rows = _read_rows(source, spec, rules, flags, manifest, selected)
    if isinstance(manifest, FoldManifest):
        test = (
            _batches(spec, rows, rules, manifest)["test"]
            if "test" in manifest.partitions
            else None
        )
        folds = tuple(
            Dataset(
                _batches(spec, rows, rules, fold), fold, source.digest
            ).training_data()
            for fold in manifest.folds
        )
        return FoldDataset(folds, test, manifest, source.digest)
    return Dataset(_batches(spec, rows, rules, manifest), manifest, source.digest)
