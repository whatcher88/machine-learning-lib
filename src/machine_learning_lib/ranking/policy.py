"""Resolve effective membership and freeze a leaderboard from a trusted train plan."""

import re
from hashlib import sha256
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, field_validator, model_validator

from ..evaluation.entry import where_columns
from ..results._tables import digest
from ..types import Batch, Direction
from .rules import Range


def resolve_logging(
    name: str | None,
    *,
    enabled: bool = True,
    task: bool | None = None,
    override: bool | None = None,
) -> bool:
    """Resolve caller, task and template flags before validation or reservation."""
    if type(enabled) is not bool or any(
        flag is not None and type(flag) is not bool for flag in (task, override)
    ):
        raise ValueError("Expected boolean leaderboard flags")
    choice = override if override is not None else task
    if not name or not name.strip():
        if choice:
            raise ValueError("Opting in requires a leaderboard name")
        return False
    return enabled if choice is None else choice


class Budget(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")
    backend: Literal["local", "sagemaker", "any"] = "local"
    runs_per_agent: PositiveInt | None = None
    seconds_per_run: PositiveInt | None = None

    @model_validator(mode="after")
    def _check_shared_store(self):
        if self.backend != "local" and self.runs_per_agent is not None:
            raise ValueError("runs_per_agent requires local execution in a shared store")
        return self


# Map YAML paths to the fields emitted by Resolution.execution_plan. Never
# allow a variable path to mask targets, evaluation policy or postprocessors.
_VARIABLES = {
    "model_name": ("model_name",),
    "evaluation.segments": ("segments",),
    "pipeline.estimator": ("pipeline.estimator",),
    "pipeline.preprocessors": ("pipeline.preprocessors",),
    "pipeline.calibration": ("pipeline.calibration",),
    "trainer.seed": ("trainer.seed",),
    "trainer.sampling": ("trainer.sampling",),
    "trainer.max_epochs": ("trainer.max_epochs",),
    "trainer.patience": ("trainer.patience",),
    "trainer.optimization": ("trainer.loss", "trainer.optimizer", "trainer.learning_rate"),
    "trainer.loader": ("trainer.batch_size", "trainer.shuffle"),
}


class LeaderboardSpec(BaseModel):
    """Validate the already parsed project leaderboard document."""

    model_config = ConfigDict(
        strict=True, frozen=True, extra="forbid", str_strip_whitespace=True, str_min_length=1
    )
    name: str
    version: PositiveInt
    reference: str
    score_on: Literal["test"] = "test"
    select_on: Literal["validation"] = "validation"
    fold_aggregation: Literal["mean"] = "mean"
    # recipe fixes everything except vary. test_rows fixes only the test and its measures.
    compare: Literal["recipe", "test_rows"] = "recipe"
    vary: tuple[str, ...] = ()
    budget: Budget = Budget()
    # How to read the ranking. No score or place depends on them, so they can change at any time.
    checks: dict[str, Range] = {}
    tie_within: float | None = Field(default=None, gt=0, lt=1)
    notes: str | None = None

    @field_validator("vary", mode="before")
    @classmethod
    def _paths(cls, value):
        if not isinstance(value, (list, tuple)) or any(
            not isinstance(path, str) or path not in _VARIABLES for path in value
        ):
            raise ValueError("Unsupported leaderboard vary path")
        if len(set(value)) != len(value):
            raise ValueError("Duplicate leaderboard vary path")
        return tuple(sorted(value))

    @model_validator(mode="after")
    def _check_compare(self):
        if self.compare == "test_rows" and self.vary:
            raise ValueError("compare: test_rows already lets everything vary, so remove vary")
        return self

    @property
    def reading(self) -> dict | None:
        """The checks, the tie and the notes, or None if there are none."""
        rules = self.model_dump(include=set(_READING), exclude_none=True)
        return {name: rule for name, rule in rules.items() if rule} or None


_READING = ("checks", "tie_within", "notes")


def _test(plan: dict) -> str:
    """Identify the scored rows, their answers and the measures, and nothing about the model."""
    # A project's own measure can change inside its package. Built-in ones cannot.
    own_measure = any(
        item["kind"] in ("metric", "evaluator")
        and not item["path"].startswith("machine_learning_lib.")
        for item in plan["components"].values()
    )
    return digest(
        {
            "package_digest": plan["package_digest"] if own_measure else None,
            "project_name": plan["project_name"],
            "problem": plan["problem"],
            "score_on": plan["options"]["score_on"],
            "evaluation": plan["fingerprints"]["evaluation"],
            "scoring": plan["fingerprints"]["scoring"],
            "frozen_scoring": plan.get("frozen_scoring"),
        }
    )


def _fixed(plan: dict, spec: "LeaderboardSpec") -> str:
    return _test(plan) if spec.compare == "test_rows" else _recipe(plan, spec.vary)


def _recipe(plan: dict, vary: tuple[str, ...]) -> str:
    # Snapshot + normalized training rules fix the source pool. Membership varies
    # with the fold plan. Paths, task, outputs and worker resources are incidental.
    fixed = {
        k: plan[k]
        for k in (
            "schema_version",
            "project_name",
            "model_name",
            "problem",
            "snapshot",
            "components_package",
            "package_digest",
            "evaluation",
            "metric_definitions",
            "segments",
        )
    }
    fixed["dataset"] = {k: v for k, v in plan["dataset"].items() if k != "uri"}
    fixed["pipeline"] = dict(plan["pipeline"])
    fixed["trainer"] = dict(plan["trainer"])
    fixed["score_on"] = plan["options"]["score_on"]
    fixed["evaluation_policy"] = plan["fingerprints"]["evaluation"]
    fixed["frozen_scoring"] = plan.get("frozen_scoring")
    fixed["scoring"] = plan["fingerprints"]["scoring"]
    fixed["test"] = plan["partitions"]["partitions"]["test"]
    fixed["components"] = {
        path: impl
        for path, impl in plan["components"].items()
        if impl["kind"] != "task" and not any(path.startswith(p + ".") for p in vary)
    }
    for path in vary:
        for item in _VARIABLES[path]:
            prefix, dot, field = item.partition(".")
            if dot:
                fixed[prefix].pop(field)
            else:
                fixed.pop(prefix)
    return digest(fixed)


class Reference(BaseModel):
    """Immutable identities needed to resume a version without rereading YAML."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")
    spec: LeaderboardSpec
    project_name: str
    decisions: tuple[tuple[str, Direction], ...]
    scoring: str
    recipe: str
    fixed: str

    @property
    def comparability_key(self) -> str:
        identity = self.model_dump()
        for name in _READING:
            del identity["spec"][name]
        if self.spec.compare == "recipe":
            # Boards saved before this option must keep their key.
            del identity["spec"]["compare"]
        else:
            # The reference may be trained again or get new data. Its test is in fixed.
            del identity["recipe"]
        return digest(identity)

    def enabled_for(self, plan: dict) -> bool:
        member = plan.get("leaderboard") or {}
        if (
            plan["project_name"] != self.project_name
            or member.get("name") != self.spec.name
            or member.get("version", self.spec.version) != self.spec.version
        ):
            raise ValueError("Expected membership of this project and leaderboard version")
        return resolve_logging(
            member["name"],
            enabled=member.get("enabled", True),
            override=plan.get("log_to_leaderboard"),
        )

    def matches(self, plan: dict) -> bool:
        return _fixed(plan, self.spec) == self.fixed

    def is_baseline(self, plan: dict) -> bool:
        return plan["task"] == "train" and _recipe(plan, ()) == self.recipe


def freeze(config: dict | LeaderboardSpec, plan: dict) -> Reference:
    """Validation is side-effect free. The first reservation pins this version."""
    spec = LeaderboardSpec.model_validate(config)
    if plan["model_name"] != spec.reference or plan["task"] != "train":
        raise ValueError("Expected the named reference train plan")
    if plan["options"]["score_on"] != "test" or not plan["partitions"]["partitions"]["test"]:
        raise ValueError("Expected a nonempty reference test population")
    scoring = plan["fingerprints"].get("scoring")
    if (
        not isinstance(scoring, str)
        or not re.fullmatch("[0-9a-f]{64}", scoring)
        or not plan["snapshot"]
        or not plan["fingerprints"].get("evaluation")
    ):
        raise ValueError("Missing reference scoring evidence")
    trainer = plan["trainer"]
    names = (trainer["optimize"], *trainer["tie_break"])
    if len(set(names)) != len(names):
        raise ValueError("Expected distinct decision metrics")
    decisions = []
    for name in names:
        definition = plan["metric_definitions"].get(name, {})
        direction = definition.get("direction")
        if (
            direction not in ("min", "max")
            or not definition.get("version")
            or "unit" not in definition
        ):
            raise ValueError(f"Incomplete reference metric definition for {name}")
        decisions.append((name, direction))
    if unknown := sorted(set(spec.checks) - set(plan["metric_definitions"])):
        raise ValueError(f"The checks name metrics that this leaderboard lacks: {unknown}")
    if trainer["direction"] != decisions[0][1]:
        raise ValueError("Reference objective direction differs from metric definition")
    return Reference(
        spec=spec,
        project_name=plan["project_name"],
        decisions=tuple(decisions),
        scoring=scoring,
        recipe=_recipe(plan, ()),
        fixed=_fixed(plan, spec),
    )


def decision_scores(metrics, decisions) -> list[float]:
    """Test scores in decision order. Lower always ranks first, so negate maximized ones."""
    return [
        metrics[f"test/{name}"] * (1 if direction == "min" else -1)
        for name, direction in decisions
    ]


def scoring_fingerprint(plan: dict, batch: Batch) -> str:
    """Observe each selected test batch at scoring time, using the plan's hash format."""
    required = {
        field.removeprefix("context.")
        for metric in plan["metric_definitions"].values()
        for field in metric["inputs"]
        if field.startswith("context.")
    }
    if board := plan.get("board"):
        required.update(where_columns(board["where"], batch.context))
    required = sorted(required)
    if batch.y is None or (required and batch.context is None):
        raise ValueError("Missing scored targets or evaluation context")
    fields = [batch.y.rename("target")]
    if batch.sample_weight is not None:
        fields.append(batch.sample_weight.rename("weight"))
    if required:
        fields.append(batch.context[required].add_prefix("context."))
    frame = pd.concat(fields, axis=1)
    hashes = pd.util.hash_pandas_object(frame, index=True).to_numpy(dtype="<u8")
    return digest(
        [
            plan["fingerprints"]["evaluation"],
            list(frame.columns),
            sha256(hashes.tobytes()).hexdigest(),
        ]
    )
