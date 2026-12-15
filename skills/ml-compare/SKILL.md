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

Use the leaderboard for a named competition and folds for multi-fit runs. Check the split, objective, direction, comparison identity and exclusions. Explain mismatches before interpreting a delta. The delta is candidate minus baseline. Lower is better when minimizing. Report the selected point, mean, sample deviation, worst selected fold and any material segment regressions. Count the shared test population once. Separate validation selection from final test evidence.
