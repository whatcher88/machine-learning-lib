"""Identity of a single attempt, derived from a validated execution plan."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

from ...results._attempts import RunAssignment
from ...results._tables import digest

Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Identifier = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-][A-Za-z0-9._-]*$")]
ImageURI = Annotated[
    str,
    Field(
        pattern=(
            r"^[0-9]{12}\.dkr\.ecr\.[a-z0-9-]+\.amazonaws\.com(\.cn)?/"
            r"[a-z0-9][a-z0-9._/-]*@sha256:[0-9a-f]{64}$"
        )
    ),
]


class Record(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid", allow_inf_nan=False)
    schema_version: Literal[1]


class TrainingRequest(Record):
    """The full resolved plan travels separately, bound by plan_sha256."""

    project_name: Identifier
    run_id: Identifier
    request_id: Annotated[str, Field(min_length=1)]
    attempt: PositiveInt
    retry_of: Identifier | None = None
    image_uri: ImageURI
    runtime_digest: Sha256
    package_digest: Sha256 | None
    input_sha256: Sha256
    plan_sha256: Sha256

    @property
    def assignment(self) -> RunAssignment:
        return RunAssignment(self.run_id, self.attempt, self.retry_of)

    @model_validator(mode="after")
    def _check_attempt(self):
        self.assignment.validate()
        return self

    @property
    def prefix(self) -> str:
        return f"projects/{self.project_name}/runs/{self.run_id}/"

    @property
    def job_name(self) -> str:
        # Keep user-provided names out of the provider's job name.
        return "ml-" + digest([self.project_name, self.request_id, self.attempt])[:48]

    @classmethod
    def from_plan(cls, plan: dict, *, run_id: str, attempt: int, retry_of: str | None = None):
        if plan["backend"] != "sagemaker" or not plan.get("cloud"):
            raise ValueError("Expected a validated SageMaker plan")
        if plan["task"] == "evaluate":
            raise ValueError("SageMaker evaluation requires staging a frozen model")
        return cls(
            schema_version=1,
            project_name=plan["project_name"],
            run_id=run_id,
            request_id=plan["request_id"],
            attempt=attempt,
            retry_of=retry_of,
            image_uri=plan["cloud"]["image_uri"],
            runtime_digest=plan["runtime_digest"],
            package_digest=plan["package_digest"],
            input_sha256=plan["snapshot"],
            plan_sha256=digest(plan),
        )

    def verify(self, plan: dict) -> None:
        if self != self.from_plan(
            plan, run_id=self.run_id, attempt=self.attempt, retry_of=self.retry_of
        ):
            raise ValueError("Training request disagrees with the pinned plan")
