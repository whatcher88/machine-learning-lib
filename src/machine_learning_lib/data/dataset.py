"""Bind a typed snapshot once and construct aligned training and scoring batches."""

import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date
from hashlib import sha256

import numpy as np
import pandas as pd

from ..registry import Registry
from ..types import Batch, DatasetSpec, TrainingData, validate_numeric_target
from .expressions import Condition, bind_condition, quote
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

    def training_data(self) -> TrainingData:
        if "train" not in self.batches:
            raise ValueError("A scoring-only dataset has no training data")
        return TrainingData(
            train=self.batches["train"],
            validation=self.batches["validation"],
            stopping=self.batches.get("inner_validation"),
            calibration=self.batches.get("calibration"),
            correction=self.batches.get("correction"),
        )

    def scoring_data(self, split: str) -> Batch:
        if split not in ("validation", "test"):
            raise ValueError(f"Expected validation or test scoring split, got {split!r}")
        if split not in self.batches:
            raise ValueError(f"Scoring split {split!r} was not loaded")
        return self.batches[split]


@dataclass(frozen=True)
class FoldDataset:
    folds: tuple[TrainingData, ...]
    test: Batch
    manifest: FoldManifest
    snapshot_digest: str

    @property
    def membership_digest(self) -> str:
        membership = [self.manifest.partitions, *(f.partitions for f in self.manifest.folds)]
        return sha256(json.dumps(membership, sort_keys=True, default=str).encode()).hexdigest()

    def scoring_data(self, split: str) -> Batch:
        if split != "test":
            raise ValueError("Each fold owns its validation batch")
        return self.test


def _projection(columns) -> str:
    return ", ".join(quote(name) for name in dict.fromkeys(columns) if name is not None)


def _label_columns(spec: DatasetSpec, rules: dict[str, Condition]) -> set[str]:
    if spec.label_column is not None:
        return {spec.label_column}
    return rules["label_condition"].columns


def _bind(
    spec: DatasetSpec,
    schema: dict[str, str],
    train_filters: tuple[str, ...],
    score_only: str | None,
) -> tuple[dict[str, Condition], dict[str, str]]:
    for field in ("key", "features", "context", "inference_context", "outcomes"):
        names = getattr(spec, field)
        if len(set(names)) != len(names) or (not names and field in ("key", "features")):
            raise ValueError(f"Invalid dataset.{field}: {names!r}")
        for name in names:
            if name not in schema:
                raise ValueError(f"Unknown dataset.{field} column {name!r}")
    for field in ("weight_column", "scoring_weight_column", "group_column", "label_column"):
        if field == "weight_column" and score_only:
            continue
        name = getattr(spec, field)
        if name is not None and name not in schema:
            raise ValueError(f"Unknown dataset.{field} column {name!r}")
    for field in ("time_col", "availability_column"):
        name = getattr(spec, field)
        if name is not None and schema.get(name) != "DATE":
            raise ValueError(f"Expected DATE column for dataset.{field} {name!r}")

    rules = {}
    normalized = {}
    if (spec.label_column is None) == (spec.label_condition is None):
        raise ValueError("Expected exactly one of dataset.label.column or dataset.label.condition")
    expressions = {
        "train_period": spec.train_period,
        "test_period": spec.test_period,
        **{f"filters[{i}]": value for i, value in enumerate(spec.filters)},
        **{f"train_filters[{i}]": value for i, value in enumerate(train_filters)},
        **{f"eval_filters[{i}]": value for i, value in enumerate(spec.eval_filters)},
    }
    if spec.validation_condition:
        expressions["validation_condition"] = spec.validation_condition
    if spec.label_condition is not None:
        expressions["label_condition"] = spec.label_condition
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
    if not targets.intersection(outcomes) or (
        spec.label_column and spec.label_column not in outcomes
    ):
        raise ValueError("Expected an outcome in the label definition")
    protected = outcomes | (set(spec.context) - set(spec.inference_context))
    protected.update({spec.weight_column, spec.scoring_weight_column, spec.availability_column})
    leaked = protected.intersection(spec.features + spec.key + spec.inference_context)
    if leaked:
        raise ValueError(
            f"Cannot use outcome or evaluation-only columns at inference: {sorted(leaked)}"
        )
    return rules, normalized


def _audit(
    source: Snapshot,
    spec: DatasetSpec,
    rules: dict[str, Condition],
    *,
    stratify: bool,
) -> pd.DataFrame:
    filters = [rules[f"filters[{i}]"].to_sql() for i in range(len(spec.filters))]
    keep = " AND ".join(f"({sql})" for sql, _ in filters) or "TRUE"
    train, train_params = rules["train_period"].to_sql()
    test, test_params = rules["test_period"].to_sql()
    pool_args = [p for _, values in filters for p in values] + train_params

    # Read only the audit columns for rows outside the requested population.
    fields = _projection((*spec.key, spec.time_col, spec.availability_column, spec.group_column))
    predicates = {"eligible": keep, "pool": train, "test": test}
    audit_args = pool_args + test_params
    if spec.validation_condition:
        # The true preassigned cutoff can be earlier than its first eligible row.
        predicate, values = rules["validation_condition"].to_sql()
        predicates["validation"] = predicate
        audit_args.extend(values)
    expressions = ", ".join(f"({sql}) IS TRUE" for sql in predicates.values())
    names = list(predicates)
    if stratify:
        # Only the eligible training pool can supply labels for split selection.
        label, params = (
            (quote(spec.label_column), [])
            if spec.label_column
            else rules["label_condition"].to_sql()
        )
        expressions += f", CASE WHEN ({keep}) AND ({train}) THEN ({label}) END"
        audit_args.extend(pool_args + params)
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
    rules: dict[str, Condition],
    flags: pd.DataFrame,
    manifest: PartitionManifest | FoldManifest,
    score_only: str | None,
) -> pd.DataFrame:
    needed = _label_columns(spec, rules).copy()
    for name, condition in rules.items():
        if name.startswith(("eval_filters[", "train_filters[")):
            needed.update(condition.columns)
    fields = _projection(
        (
            *spec.key,
            *spec.features,
            *spec.context,
            *spec.inference_context,
            None if score_only else spec.weight_column,
            spec.scoring_weight_column,
            *sorted(needed),
        )
    )
    filters = [rules[f"filters[{i}]"].to_sql() for i in range(len(spec.filters))]
    keep = " AND ".join(f"({sql})" for sql, _ in filters) or "TRUE"
    args = [p for _, values in filters for p in values]
    if score_only is None:
        train, train_params = rules["train_period"].to_sql()
        test, test_params = rules["test_period"].to_sql()
        where = f"({keep}) AND (({train}) OR ({test}))"
        args.extend(train_params + test_params)
        expected = flags.index[flags.eligible & (flags.pool | flags.test)]
    else:
        # Restrict feature, context and label reads to the frozen scoring keys.
        period = "test_period" if score_only == "test" else "train_period"
        condition, params = rules[period].to_sql()
        args.extend(params)
        expected = flags.index[flags.index.isin(manifest.partitions[score_only])]
        source.db.register("_ml_selected", expected.to_frame(index=False))
        keys = _projection(spec.key)
        where = f"({keep}) AND ({condition}) AND ({keys}) IN (SELECT {keys} FROM _ml_selected)"
    rows = source.read(fields, where=where, where_args=args).set_index(list(spec.key), drop=False)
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
        raise ValueError(f"Expected finite nonnegative weights with a positive total in {name}")
    return values


def _batches(
    spec: DatasetSpec,
    rows: pd.DataFrame,
    rules: dict[str, Condition],
    manifest: PartitionManifest | FoldManifest,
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
                part = part.loc[rules[f"eval_filters[{i}]"].evaluate(part).fillna(False)]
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


def load_dataset(
    spec: DatasetSpec,
    *,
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
    """Read a local snapshot, plan the training pool and freeze its ordered source keys.

    For a frame source supply the input DataFrame separately. Project sources and
    processors use the same registry as their project. A persisted partition manifest
    can be supplied to replay a holdout without drawing it again. For a frozen
    model, score_only="test" or "validation" skips training batches and fit-only
    columns. Random validation requires the full eligible pool or frozen keys.
    Columns used only by train_filters travel in training context so the trainer
    can select estimator rows after the preprocessor has seen the full fold.
    With cv, the task defines the folds and shares one frozen test batch.
    """
    if score_only not in (None, "test", "validation"):
        raise ValueError("score_only must be 'test' or 'validation'")
    if cv is not None:
        if score_only or replay is not None:
            raise ValueError("Fold planning cannot replay a single holdout")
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
        outcomes_through = declared if outcomes_through is None else min(declared, outcomes_through)

    with open_snapshot(spec, registry or Registry(), frame) as source:
        if score_only == "test":
            spec = replace(spec, group_column=None, validation_condition=None)
        rules, normalized = _bind(
            spec, source.schema(), () if score_only else train_filters, score_only
        )
        stratify = (
            score_only != "test"
            and replay is None
            and (spec.stratify or spec.split_method == "stratified")
        )
        if cv is not None:
            stratify = cv["splitter"] == "stratified"
        flags = _audit(source, spec, rules, stratify=stratify)
        policy = {
            "split_seed": spec.split_seed,
            "test_start": rules["test_period"].lower_bound(spec.time_col)
            if spec.time_col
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
            manifest = plan_folds(flags, folds=cv["folds"], splitter=cv["splitter"], **policy)
        else:
            manifest = plan_partitions(
                flags,
                split_method=spec.split_method,
                validation_size=spec.validation_size,
                stratify=spec.stratify,
                replay=replay,
                score_only=score_only,
                validation_start=date.fromisoformat(spec.validation_start)
                if spec.validation_start
                else None,
                **policy,
            )
        rows = _read_rows(source, spec, rules, flags, manifest, score_only)
    if isinstance(manifest, FoldManifest):
        test = _batches(spec, rows, rules, manifest)["test"]
        folds = tuple(
            Dataset(_batches(spec, rows, rules, fold), fold, source.digest).training_data()
            for fold in manifest.folds
        )
        return FoldDataset(folds, test, manifest, source.digest)
    return Dataset(_batches(spec, rows, rules, manifest), manifest, source.digest)
