---
name: ml-experiment
description: Run one or more authorized YAML tasks for a single experiment, with distinct request IDs and explicit agent attribution.
---

Use the selected project and an allowed recipe change. Check the declared split, objective, task, profile, tracking destination and budget. For an existing leaderboard, preserve the reference recipe and edit a child template.

Start from a testable question. Pick a project-unique experiment ID or inspect the existing one with ml experiment EXPERIMENT --json. Reuse that ID for all tasks answering the same question. Give each new task or changed recipe its own request ID. Keep the experiment ID, agent, request ID and other arguments identical across preview and execution.

On the first task include the hypothesis and any authorized --baseline-run-id, --max-runs, --max-seconds or --max-test-runs. Experiment limits apply to local runs in a shared store.

```sh
ml components --kind task --json
ml validate TEMPLATE --task TASK --experiment-id EXPERIMENT --hypothesis "QUESTION" --request-id REQUEST --agent AGENT --show-resolved --json
ml run TEMPLATE --task TASK --experiment-id EXPERIMENT --hypothesis "QUESTION" --request-id REQUEST --agent AGENT --json
```

Validation reserves nothing. Run only within the requested scope, including any configured publication. Use --no-leaderboard for an explicit opt-out on both commands. After an interruption, check the existing attempt first. A failed fit needs --retry-failed and consumes another enabled attempt. A pending publication needs a publication retry by run ID. Inspect ml experiment EXPERIMENT --json after each task. Use validation evidence for selection. Stop at the requested scope, stop condition or budget limit. Return the experiment ID and each run ID, status and measured outcome. If the project uses the W&B leaderboard page, rebuild it with the ml-dashboard skill after the last run.

For SageMaker, pass the YAML --profile PROFILE to validation and submission. Check the caller account, image digest, snapshot, instance and limits against the authorized target. A dry run reads provider state. A submission can incur charges.

```sh
ml submit TEMPLATE --profile PROFILE --task TASK --experiment-id EXPERIMENT --hypothesis "QUESTION" --request-id REQUEST --agent AGENT --dry-run --json
```

Only submit within the authorized budget by repeating the reviewed command without --dry-run. Keep both returned IDs. Before local sync, repeat the same experiment definition on each related submission. Use ml job status RUN_ID --profile PROFILE --json after a disconnect. Wait for Completed, then use ml sync --profile PROFILE --run-id RUN_ID --json before inspecting local results. Check a pending import by run ID before considering a new fit.
