---
name: ml-results
description: Find historical machine-learning-lib runs and inspect or chart stored metrics, folds or artifacts without training.
---

Check ML_PROJECT and the local database first. Narrow the search with the requested experiment ID, template, task, label or exact run ID. Use the experiment summary to recover the original question and conclusion.

```sh
ml db status --json
ml experiments --limit 5 --json
ml experiment EXPERIMENT --json
ml runs --experiment-id EXPERIMENT --json
ml runs --template TEMPLATE --task TASK --status completed --limit 5 --json
ml inspect RUN_ID --json
ml table RUN_ID folds --limit 10 --json
```

Pin IDs before interpreting outputs. For the latest successful run use completion order. For the best eligible run use ml leaderboard NAME --json. Check available artifacts before reading tables. Cite experiment ID, status, run ID, split, score, direction and freshness. Identify gaps when the local store may be stale. Skip model export for summary questions.

For charts, pin a completed run and discover its available views. Use the chart command directly.

```sh
ml chart RUN_ID --list --json
ml chart RUN_ID learning_curve --json
ml chart RUN_ID cross_validation --json
```

Use the requested preset when present. Omit its name for the task default. Choose a saved metric with --metric. Pass --title, --subtitle and --caption for custom text. For a custom chart use ml chart RUN_ID table --table NAME --kind line --x FIELD --y FIELD --json. Repeat --y for multiple measures. Use --color, --facet-col and --facet-row for groups. For local CSV or Parquet replace RUN_ID table --table NAME with --data FILE.

Embed the absolute files.png path in chat and link files.html for interaction. Report warnings. If only HTML is available, explain the missing PNG dependency. If the requested evidence is absent, report what was recorded and what is missing. Keep the original selection and identify which splits were measured. Never invent a training curve or rerun training to answer a saved-results request.
