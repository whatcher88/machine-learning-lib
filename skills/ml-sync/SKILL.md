---
name: ml-sync
description: Refresh specific machine-learning-lib results from a trusted local store or verify known provider records.
---

Check the destination ML_PROJECT and ml db status --json. Limit imports to the requested run or template, optionally narrowed by task. Import only from an authorized, trusted copy of the same project. Bring in a referenced baseline before a dependent finding.

```sh
ml sync --from-project SOURCE_DIR --run-id RUN_ID --json
ml sync --from-project SOURCE_DIR --template TEMPLATE --task TASK --json
```

Choose one scope. Without --from-project the configured provider can reconcile records already known locally. This cannot discover missing cloud runs. Report imported, refreshed, pending, disputed or unresolved IDs and the updated freshness. Stop on conflict. Sync requires no fit, model load or provider write.
