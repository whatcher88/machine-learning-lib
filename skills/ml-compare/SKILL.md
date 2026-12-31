---
name: ml-compare
description: Compare two machine-learning-lib runs by ID using eligibility, metric deltas, fold variation and segments.
---

Resolve both IDs in the same ML_PROJECT. Put the candidate first on the CLI.

```sh
ml compare CANDIDATE BASELINE --segments --json
ml leaderboard NAME --json
ml folds CANDIDATE --json
```

If the leaderboard file has a `metrics` block with `segments`, also run `ml segments NAME --entry CANDIDATE --entry BASELINE --json`. Leave NAME out when the file is leaderboard.yaml in the folder of the model. It opens ranked entries only. Compare the two in `all` (the rows that count) and in each segment, with its `rows`. It gives values, not deltas. An entry in `not_scored` has no scores by segment: report the reason.

Use the leaderboard for a named competition and folds for multi-fit runs. Check the split, objective, direction, comparison identity and exclusions. Explain mismatches before interpreting a delta. The delta is candidate minus baseline. Lower is better when minimizing. Report the selected point, mean, sample deviation, worst selected fold and any material segment regressions. Count the shared test population once. Separate validation selection from final test evidence.
