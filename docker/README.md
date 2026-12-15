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
| `extras` | Library dependency groups for the runtime check. Use `["aws"]` for the training base and include other required extras such as `"torch"` |
| `consumer` | For projects with custom components, an object with `package`, `filename` and the expected `catalog` array of `kind`, `name`, `path` records |

Obtain the expected catalog from a trusted local `ml.components(project=project)`
result, omitting built-ins. Review the wheel contents and hashes at lock creation.
The context accepts only named, hashed wheels and checks common accidental
credential and data inclusions in the consumer. Hashes cannot establish trust
in a wheel's contents or build backend.

The shared base installs the library wheel and its full dependency closure,
including boto3 and its dependencies. Both CPU and CUDA recipes import the SDK and launcher during the build. Use
`build_base(target=base_lock, wheelhouse=wheelhouse)` to get a local image ID.
A separate base release must establish its trusted registry digest. The consumer
inherits the verified base pins and adds only new dependencies. The builder uses
the project's normal wheel helper and compares the exact bytes to the lock.
Only the consumer wheel is retained in `/opt/wheelhouse/`. Other wheels enter
the installer through a read-only build mount.

## Project image commands

Choose the project with `ML_PROJECT` or `--project`. Given the receipt path
`images/cpu.json`, the default target is `images/cpu.lock.json`. Additional
dependency wheels come from `.ml/wheelhouse/`. Override the target on both
commands with `--target` and the wheel directory on build with `--wheelhouse`.

```sh
ml image build --profile remote --json
```

The builder saves the inspected image ID and evidence under `.ml/images/`.
For authorized publication, authenticate Docker to the chosen ECR registry
and run `ml image push --profile remote --json`. The Python equivalents are
`ml.build_image(profile="remote")` and `ml.push_image(profile="remote")`.
Push rechecks the consumer wheel and the inspected image, verifies the
registry digest and config ID, then atomically writes the YAML receipt.
A failed verification can leave an uploaded tag without a receipt.

## Container handoff

Both bases run `python -I -B -m machine_learning_lib.backends.cloud.container`.
The [launcher](../src/machine_learning_lib/backends/cloud/container.py) accepts
SageMaker's `train` argument. It verifies the launcher environment, request,
image, installed lock, retained wheel and staged Parquet snapshot, then executes
the shared worker in a private directory. It publishes the completion manifest
last and attempts tracking after the result is recoverable. On restart, the
launcher verifies an existing completion before retrying tracking. See the
[parity rehearsal](../docs/cloud.md#prepare-a-live-parity-check) for the
submission and recovery commands.

The standard test suite includes the image checks. To run them separately,
use `python -I -W error -m pytest -q tests/cloud/images` against an installed wheel
and a copy of the tests outside the checkout. The wheel must include the Python
modules and all three Dockerfile recipes.
