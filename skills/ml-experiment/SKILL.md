---
name: ml-experiment
description: Validate or run a machine-learning-lib YAML task with an explicit agent, request ID and leaderboard policy.
---

Use the selected project and an allowed recipe change. Check the declared split, objective, task, profile, tracking destination and budget. For an existing leaderboard, preserve the reference recipe and edit a child template. Reuse the same agent and request ID across preview and execution.

```sh
ml components --kind task --json
ml validate TEMPLATE --task TASK --request-id REQUEST --agent AGENT --show-resolved --json
ml run TEMPLATE --task TASK --request-id REQUEST --agent AGENT --json
```

Validation reserves nothing. Run only within the requested scope, including any configured publication. Use --no-leaderboard for an explicit opt-out on both commands. A changed recipe needs a new request ID. After an interruption, check the existing attempt first. A failed fit needs --retry-failed and consumes another enabled attempt. A pending publication needs a publication retry by run ID. Stop after the requested run or at the budget limit. Return the run ID, status and measured outcome.

For SageMaker, pass the YAML --profile PROFILE to validation and submission. Check the caller account, image digest, snapshot, instance and limits against the authorized target. A dry run reads provider state. A submission can incur charges.

```sh
ml submit TEMPLATE --profile PROFILE --task TASK --request-id REQUEST --agent AGENT --dry-run --json
```

Only submit within the authorized budget by repeating the reviewed command without --dry-run. Keep the returned run ID. Use ml job status RUN_ID --profile PROFILE --json after a disconnect. Wait for Completed, then use ml sync --profile PROFILE --run-id RUN_ID --json before inspecting local results. Check a pending import by run ID before considering a new fit.
