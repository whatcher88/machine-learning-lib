---
name: ml-report
description: Record a machine-learning-lib finding against a pinned run, including measured evidence or an observed failure.
---

Inspect the target experiment, run and prior findings. Confirm the requested write and any configured provider publication are authorized. Supply a unique finding_id, attributable author, conclusion and applicable evidence selectors. For a comparison include baseline_run_id. Use the project metric and output table names.

```sh
ml experiment EXPERIMENT --json
ml inspect RUN_ID --json
ml findings --run-id RUN_ID --json
ml report RUN_ID --stdin --json < finding.json
```

Keep authored hypotheses and proposed follow-ups separate from values calculated by the store. For failures describe the observed error and omit unmeasured scores. Verify the returned run and finding IDs. If publication is pending, inspect ml db status --json and retry only the authorized publication with ml publish RUN_ID --finding-id FINDING_ID --json. Stop on a disputed receipt.

When the requested experiment is complete and all jobs are accounted for, use ml finish-experiment EXPERIMENT --conclusion "CONCLUSION" --json. Include --best-run-id RUN_ID for a selected completed member, --next-experiment "QUESTION" for a follow-up or --status abandoned to record a stopped investigation. With tracking configured this also publishes the conclusion. If it is pending, retry only the authorized publication with ml publish --experiment-id EXPERIMENT --json. Leave ongoing experiments open.

If the project uses the W&B leaderboard page, rebuild it with the ml-dashboard skill once the last finding or conclusion is sent.
