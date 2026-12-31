"""Stable identities calculated after data and packaging supply their digests."""

import ast
import inspect
import json
from dataclasses import asdict, dataclass, field
from datetime import date
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from ..registry import Entry
from ..types import ResolvedRequest
from ._schema import Leaderboard


def _expression(source):
    return ast.unparse(ast.parse(source.strip(), mode="eval").body)


def _json_scalar(value):
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported plan value {type(value).__name__}")


def _without_credentials(value):
    # Custom component parameters may contain nested client options.
    if isinstance(value, dict):
        return {
            key: _without_credentials(v)
            for key, v in value.items()
            if key.lower()
            not in {
                "credentials",
                "password",
                "token",
                "secret",
                "api_key",
                "access_token",
                "aws_access_key_id",
                "aws_secret_access_key",
                "aws_session_token",
            }
        }
    if isinstance(value, (tuple, list)):
        return [_without_credentials(v) for v in value]
    return value


def _digest(value: object) -> str:
    canonical = json.dumps(
        _without_credentials(value), sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return sha256(canonical.encode()).hexdigest()


def request_body(request: ResolvedRequest) -> dict:
    """Turn a request into plain values. One without a board keeps the digests of older versions."""
    body = asdict(request)
    if request.board is None:
        del body["board"]
    return body


@dataclass(frozen=True)
class Resolution:
    request: ResolvedRequest
    sources: dict[str, Path]
    parent_digests: dict[Path, str]
    components: dict[str, Entry]
    leaderboard: Leaderboard | None
    metric_definitions: dict = field(default_factory=dict)
    task_logging: bool | None = None

    def _body(self, snapshot_digest, membership_digest, package_digest) -> dict:
        body = request_body(self.request)
        data = body["dataset"]
        data["uri"] = str(data["uri"])
        for key in ("train_period", "test_period", "label_condition", "label_definition"):
            if data[key]:
                data[key] = _expression(data[key])
        data["filters"] = [_expression(value) for value in data["filters"]]
        data["eval_filters"] = [_expression(value) for value in data["eval_filters"]]
        if board := body.get("board"):
            for key in ("test", "validation", "where"):
                if board[key]:
                    board[key] = _expression(board[key])
        trainer = body["trainer"]
        trainer["train_filters"] = [_expression(value) for value in trainer["train_filters"]]
        body["snapshot"] = snapshot_digest
        body["membership"] = membership_digest
        body["leaderboard"] = self.leaderboard.model_dump() if self.leaderboard else None
        body["components"] = {
            k: {"kind": e.kind, "name": e.name, "path": e.path} for k, e in self.components.items()
        }
        body["package_digest"] = package_digest
        body["metric_definitions"] = self.metric_definitions

        def defaults(item, path):
            entry = self.components[path + ".name"]
            if inspect.isclass(entry.symbol):
                item["parameters"] = entry.settings(item["parameters"])

        pipeline = body["pipeline"]
        defaults(pipeline["estimator"], "pipeline.estimator")
        for i, group in enumerate(pipeline["preprocessors"]):
            for j, step in enumerate(group["steps"]):
                defaults(step, f"pipeline.preprocessors.{i}.steps.{j}")
        for i, step in enumerate(pipeline["postprocessors"]):
            defaults(step, f"pipeline.postprocessors.{i}")
        if pipeline["calibration"]:
            defaults(pipeline["calibration"], "pipeline.calibration")
        if trainer["sampling"]:
            defaults(trainer["sampling"], "trainer.sampling")
        for i, metric in enumerate(body["evaluation"]):
            defaults(metric, f"evaluation.metrics.{i}")
        return _without_credentials(body)

    def fingerprints(
        self,
        *,
        snapshot_digest: str,
        membership_digest: str,
        package_digest: str | None = None,
    ) -> dict[str, str]:
        """Use content identities, never the request ID, storage URI or YAML paths."""
        body = self._body(snapshot_digest, membership_digest, package_digest)
        del body["request_id"]
        data = body["dataset"]
        del data["uri"]
        board = body.get("board")
        if board:
            del board["uri"]
        recipe = {k: body[k] for k in ("problem", "dataset", "pipeline", "trainer", "evaluation")}
        policy = {
            "evaluation": body["evaluation"],
            "metric_definitions": body["metric_definitions"],
            "tie_break": body["trainer"]["tie_break"],
            "implementations": [
                e.path for e in self.components.values() if e.kind in ("metric", "evaluator")
            ],
            "score_on": self.request.options.score_on,
            "optimize": self.request.trainer.optimize,
            "direction": self.request.trainer.direction,
        }
        if board:
            # The leaderboard fixes the answer and the rows that count, whatever the config says.
            policy["board"] = {k: board[k] for k in ("label", "label_dtype", "where")}
        else:
            policy |= {
                "label": (
                    {"definition": data["label_definition"], "dtype": data["label_dtype"]}
                    if data["label_definition"]
                    else data["label_condition"] or {"column": data["label_column"]}
                ),
                "horizon": data["horizon_days"],
                "weights": data["scoring_weight_column"],
                "eval_filters": data["eval_filters"],
                "target": {
                    k: body["pipeline"][k]
                    for k in ("units", "scale", "classes", "positive_class")
                },
            }
        return {
            "recipe": _digest(recipe),
            "evaluation": _digest(policy),
            "membership": _digest([snapshot_digest, membership_digest]),
            "run": _digest(body),
        }

    def execution_plan(self, dataset, *, package_digest: str | None = None) -> dict:
        """Capture the exact planned inputs and independent scored population before execution."""
        if self.request.components_package and not package_digest:
            raise ValueError("A consumer project requires its training wheel digest")
        identities = {
            "snapshot_digest": dataset.snapshot_digest,
            "membership_digest": dataset.membership_digest,
            "package_digest": package_digest,
        }
        body = self._body(**identities)
        scores = dataset.scoring_data(self.request.options.score_on)
        if self.request.options.outputs.get("segments"):
            from ..evaluation import segment_digest, segment_schema, validate_segments

            validate_segments(self.request.segments, segment_schema(scores))
            body["segment_digest"] = segment_digest(self.request.segments)
        required = {
            name.removeprefix("context.")
            for definition in self.metric_definitions.values()
            for name in definition["inputs"]
            if name.startswith("context.")
        }
        board = self.request.board
        if board:
            from ..evaluation.entry import where_columns

            required.update(where_columns(board.where, scores.context))
        required = sorted(required)
        fields = [scores.y.rename("target")]
        if scores.sample_weight is not None:
            fields.append(scores.sample_weight.rename("weight"))
        if required:
            fields.append(scores.context[required].add_prefix("context."))
        frame = pd.concat(fields, axis=1)
        # Hash ordered rows and their keys, independently of fold selection and file layout.
        hashes = pd.util.hash_pandas_object(frame, index=True).to_numpy(dtype="<u8")
        fingerprints = self.fingerprints(**identities)
        fingerprints["scoring"] = _digest(
            [
                fingerprints["evaluation"],
                list(frame.columns),
                sha256(hashes.tobytes()).hexdigest(),
            ]
        )
        body["partitions"] = asdict(dataset.manifest)
        # Evaluation filters run after assignment, and a leaderboard has its own order of rows.
        # Ranking verifies actual scored keys.
        if self.request.options.score_on == "test" and (self.request.dataset.eval_filters or board):
            body["scored_keys"] = scores.keys.tolist()
        body["fingerprints"] = fingerprints
        return json.loads(json.dumps(body, default=_json_scalar, allow_nan=False))
