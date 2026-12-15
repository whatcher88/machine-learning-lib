---
name: ml-results
description: Find historical machine-learning-lib runs and inspect stored metrics, folds or artifacts without training.
---

Check ML_PROJECT and the local database first. Narrow the search with the requested template, task, experiment label or exact run ID.

```sh
ml db status --json
ml runs --template TEMPLATE --task TASK --status completed --limit 5 --json
ml inspect RUN_ID --json
ml table RUN_ID folds --limit 10 --json
```

Pin IDs before interpreting outputs. For the latest successful run use completion order. For the best eligible run use ml leaderboard NAME --json. Check available artifacts before reading tables. Cite status, run ID, split, score, direction and freshness. Identify gaps when the local store may be stale. Skip model export for summary questions.
