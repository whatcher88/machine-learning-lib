"""Reviewed, platform-specific inputs to one offline image layer."""

import json
import re
from hashlib import sha256
from typing import Annotated, Literal

from packaging.utils import parse_wheel_filename
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ....artifacts.wheel import check_package
from ..images import Export
from ..request import Record, Sha256

Digest = Annotated[str, Field(pattern=r"^sha256:[0-9a-f]{64}$")]
Device = Literal["cpu", "cuda"]


class Consumer(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")
    package: str
    filename: str
    catalog: tuple[Export, ...]


def _check_filename(filename: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._+-]*\.whl", filename):
        raise ValueError("Expected a wheel basename")
    name, _, _, tags = parse_wheel_filename(filename)
    for tag in tags:
        if tag.platform != "any" and not re.fullmatch(
            r"(linux|manylinux(1|2010|2014|_2_[0-9]+))_x86_64", tag.platform
        ):
            continue
        if tag.interpreter in {"py3", "py311", "cp311"} and tag.abi in {
            "none",
            "abi3",
            "cp311",
        }:
            return name
        if tag.abi == "abi3" and re.fullmatch(r"cp3([2-9]|10)", tag.interpreter):
            return name
    raise ValueError(f"Wheel is not for Linux amd64 Python 3.11: {filename}")


class TargetLock(Record):
    """One wheel per distribution added by this layer, including the consumer."""

    base_image: Annotated[
        str,
        Field(
            pattern=(
                r"^[a-z0-9][a-z0-9._/-]*(:[0-9]+/[a-z0-9._/-]+)?"
                r"(:[a-zA-Z0-9_][a-zA-Z0-9_.-]*)?@sha256:[0-9a-f]{64}$"
            )
        ),
    ]
    platform: Literal["linux/amd64"] = "linux/amd64"
    python: Literal["3.11"] = "3.11"
    device: Device
    wheels: dict[str, Sha256]
    extras: tuple[str, ...] = ()
    consumer: Consumer | None = None

    @model_validator(mode="after")
    def check_inputs(self):
        names = {_check_filename(file) for file in self.wheels}
        if len(names) != len(self.wheels):
            raise ValueError("Duplicate distribution in wheel lock")
        if self.consumer:
            check_package(self.consumer.package)
            if self.consumer.filename not in self.wheels:
                raise ValueError("Missing consumer wheel hash")
        if any(not re.fullmatch("[a-z0-9][a-z0-9-]*", extra) for extra in self.extras):
            raise ValueError("Expected normalized extra names")
        return self

    @property
    def base_digest(self) -> str:
        return self.base_image.split("@")[1]

    @property
    def digest(self) -> str:
        return sha256(
            json.dumps(self.model_dump(mode="json"), sort_keys=True).encode()
        ).hexdigest()
