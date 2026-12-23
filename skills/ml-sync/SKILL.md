---
name: ml-sync
description: Refresh specific machine-learning-lib results from a trusted local project or SageMaker profile, or verify known provider records.
---

Check the destination ML_PROJECT and ml db status --json. Limit imports to the requested run or template, optionally narrowed by task. Import only from an authorized, trusted copy of the same project. Bring in a referenced baseline before a dependent finding.

```sh
ml sync --profile PROFILE --run-id RUN_ID --json
ml sync --profile PROFILE --template TEMPLATE --task TASK --json
ml sync --from-project SOURCE_DIR --run-id RUN_ID --json
ml sync --from-project SOURCE_DIR --template TEMPLATE --task TASK --json
```

Choose one source and one scope. Use --profile for a trusted SageMaker profile in the destination YAML and check the intended AWS identity. Use --from-project for a local source. When tracking is configured, an import also sends runs and findings that W&B does not have. With neither option, sync only reconciles locally known records with the configured tracker.

Check each returned status. Inspect imported or refreshed runs with ml inspect RUN_ID --json. Report pending, disputed or unresolved IDs and the updated freshness. Stop on conflict. Sync requires no fit or model load. If a tracking status is pending with an error, retry with ml publish RUN_ID --json.
