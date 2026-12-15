# Offline image inputs

The three Dockerfiles here link to the recipes shipped in the library wheel. Use
`machine_learning_lib.backends.cloud.build` to generate a temporary context. Never
send a checkout or an unfiltered wheelhouse to the builder.

## Trust and prerequisites

Use a local Docker Buildx builder with the digest-pinned parent already loaded.
Keep the builder offline, including its registry resolver. The adapter checks
local availability, sets `--pull=false` and disables networking for build steps
and inspection. The Python entry point, pip and system libraries must already
exist in the trusted Linux amd64 Python 3.11 parent. Select a CUDA-compatible
parent and CUDA-enabled Torch wheels for the GPU recipe. The probe checks the
Torch build. Driver compatibility and device availability need a GPU host.

Supply a reviewed JSON `TargetLock` for each layer. Keep this file and the
wheelhouse outside the project distribution. The lock contains only these inputs.

| Field | Value |
|---|---|
| `schema_version` | `1` |
| `base_image` | The trusted parent reference with `@sha256:` and its 64 hexadecimal digest characters. For consumer builds the reference must match the YAML image base, including any tag. |
| `platform`, `python`, `device` | `linux/amd64`, `3.11`, and either `cpu` or `cuda` |
| `wheels` | A map from each exact wheel basename added in this layer to its lowercase SHA-256 hex digest. Include the consumer wheel here if present. |
| `extras` | Optional list of library extras for the runtime dependency check, such as `["torch"]` |
| `consumer` | For projects with custom components, an object with `package`, `filename` and the expected `catalog` array of `kind`, `name`, `path` records |

Obtain the expected catalog from a trusted local `ml.components(project=project)`
result, omitting built-ins. Review the wheel contents and hashes at lock creation.
The context accepts only named, hashed wheels and checks common accidental
credential and data inclusions in the consumer. Hashes cannot establish trust
in a wheel's contents or build backend.

The shared base installs the library wheel and its full dependency closure,
including any provider packages required at runtime. Use
`build_base(target=base_lock, wheelhouse=wheelhouse)` to get a local image ID.
A separate base release must establish its trusted registry digest. The consumer
inherits the verified base pins and adds only new dependencies. The builder uses
the project's normal wheel helper and compares the exact bytes to the lock.
Only the consumer wheel is retained in `/opt/wheelhouse/`. Other wheels enter
the installer through a read-only build mount.

## CLI handoff

```python
from pathlib import Path
import machine_learning_lib as ml
from machine_learning_lib.backends.cloud.build import (
    BuiltImage, TargetLock, build_image, publish_image,
)

project = ml.project()
target = TargetLock.model_validate_json(Path(lock_path).read_bytes())
built = build_image(project, profile, target=target, wheelhouse=Path(wheelhouse))
# Store built.model_dump_json() locally between commands.
# Restore with BuiltImage.model_validate_json(...) for a separately authorized push.
```

For an authorized publication, call
`publish_image(project, profile, built, target=target, registry_id=account_id)`.
Docker must already be authenticated to that ECR registry. The adapter uses
a region-bound ECR client for manifest verification. Both functions accept
`docker=`, and publication accepts `ecr=` for offline doubles. The caller owns
atomic persistence of the returned `ImageReceipt.model_dump_json()` at the
selected YAML receipt path. A failed verification can leave an uploaded tag
without a receipt. The adapter verifies the pushed digest and config ID and
never resolves a mutable tag for a training request.

## Container handoff

Both bases run `python -I -B -m machine_learning_lib.backends.cloud.container`.
The integration-owned module must accept SageMaker's `train` argument and exit
nonzero on error. It must read and verify staged inputs, obtain the job image URI
from trusted launcher metadata, and provide a private result store. Use the
installed image payload directly.

```python
from machine_learning_lib.backends.cloud.build import training_inputs
from machine_learning_lib.backends.cloud.worker import execute

lock, wheel = training_inputs()
execute(job, plan, snapshot, image_uri=image_uri, lock=lock, wheel=wheel, store=store)
```

The launcher owns publication and completion handling. The probe uses
`/opt/ml-image/target.json` and `/opt/ml-image/environment.lock` independently of
any project files. It can run before the launcher has been integrated.
Check the launcher import in the installed wheel before releasing a base.

The standard test suite includes the image checks. To run them separately,
use `python -I -W error -m pytest -q tests/cloud/images` against an installed wheel
and a copy of the tests outside the checkout. The wheel must include the Python
modules and all three Dockerfile recipes.
