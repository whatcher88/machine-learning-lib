---
name: ml-findings
description: Review attributed machine-learning-lib findings, prior conclusions and failed attempts for a run or leaderboard.
---

Use the selected ML_PROJECT. Read by exact run ID or review a named competition, including unsuccessful attempts when relevant.

```sh
ml findings --run-id RUN_ID --json
ml findings NAME --include-failures --json
```

Follow superseded findings and baseline IDs. Verify cited metrics and splits against ml inspect RUN_ID --json. Distinguish measured deltas, author interpretation and proposed experiments. Report run and finding IDs, attribution, unresolved failures and any uncertainty from stale results.
