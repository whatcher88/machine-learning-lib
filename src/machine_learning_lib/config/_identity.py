"""Stable identities calculated after data and packaging supply their digests."""

import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

from ..registry import Entry
from ..types import ResolvedRequest
from ._schema import Leaderboard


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


@dataclass(frozen=True)
class Resolution:
    request: ResolvedRequest
    sources: dict[str, Path]
    parent_digests: dict[Path, str]
    components: dict[str, Entry]
    leaderboard: Leaderboard | None

    def fingerprints(
        self, *, snapshot_digest: str, membership_digest: str, package_digest: str | None = None
    ) -> dict[str, str]:
        """Use content identities, never the request ID, storage URI or YAML paths."""
        body = asdict(self.request)
        del body["request_id"]
        data = body["dataset"]
        del data["uri"]
        body["snapshot"] = snapshot_digest
        body["membership"] = membership_digest
        body["leaderboard"] = self.leaderboard.model_dump() if self.leaderboard else None
        body["components"] = {
            k: {"kind": e.kind, "name": e.name, "path": e.path} for k, e in self.components.items()
        }
        body["package_digest"] = package_digest
        recipe = {k: body[k] for k in ("problem", "dataset", "pipeline", "trainer", "evaluation")}
        policy = {
            "evaluation": body["evaluation"],
            "implementations": [
                e.path for e in self.components.values() if e.kind in ("metric", "evaluator")
            ],
            "score_on": self.request.options.score_on,
            "optimize": self.request.trainer.optimize,
            "direction": self.request.trainer.direction,
            "label": self.request.dataset.label_condition,
            "horizon": self.request.dataset.horizon_days,
        }
        return {
            "recipe": _digest(recipe),
            "evaluation": _digest(policy),
            "membership": _digest([snapshot_digest, membership_digest]),
            "run": _digest(body),
        }
