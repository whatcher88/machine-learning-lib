"""Docker CLI boundary. Inspect by immutable local config ID, never by tag."""

import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import TypeAdapter

from .evidence import Evidence
from .target import Digest, TargetLock


def _docker(*args: str) -> str:
    return subprocess.run(
        ["docker", *args], text=True, stdout=subprocess.PIPE, check=True
    ).stdout.strip()


class Docker:
    """Use a local builder with preloaded parents and an authenticated push destination."""

    def build(self, context: Path, target: TargetLock) -> str:
        actual = _docker(
            "image", "inspect", "--format", "{{.Os}}/{{.Architecture}}", target.base_image
        )
        if actual != target.platform:
            raise ValueError("Wrong base platform")
        with TemporaryDirectory() as directory:
            iid = Path(directory) / "image.id"
            _docker(
                "buildx",
                "build",
                "--load",
                "--provenance=false",
                "--pull=false",
                "--network=none",
                "--platform",
                target.platform,
                "--iidfile",
                str(iid),
                "--build-arg",
                f"BASE_IMAGE={target.base_image}",
                str(context),
            )
            return TypeAdapter(Digest).validate_python(iid.read_text().strip())

    def inspect(self, image_id: str) -> Evidence:
        result = _docker(
            "run",
            "--rm",
            "--pull=never",
            "--network=none",
            "--entrypoint",
            "python",
            TypeAdapter(Digest).validate_python(image_id),
            "-I",
            "-B",
            "-m",
            "machine_learning_lib.backends.cloud.build.probe",
        )
        return Evidence.model_validate_json(result)

    def push(self, image_id: str, destination: str) -> str:
        TypeAdapter(Digest).validate_python(image_id)
        tagged = f"{destination}:ml-{image_id.split(':')[1]}"
        _docker("image", "tag", image_id, tagged)
        output = _docker("image", "push", tagged)
        found = re.findall(r"\bdigest: (sha256:[0-9a-f]{64})\b", output)
        if len(found) != 1:
            raise ValueError("Expected a single registry digest from docker push")
        return found[0]
