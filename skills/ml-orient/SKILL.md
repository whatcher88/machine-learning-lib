---
name: ml-orient
description: Plan a machine-learning-lib experiment from a project leaderboard, recent attempts, budget and prior findings.
---

Read the selected ML_PROJECT guide, template and leaderboard file. The file is leaderboard.yaml in the folder of the model, or else leaderboards/NAME.yaml. With the first one, leave NAME out of the commands below. Check the reference, version, allowed variations, backend and budget. If the file has a `metrics` block, read the metrics and the gates in it, not in the config: a config there has no `evaluation` and no `trainer.strategy`, and the file has no allowed variations. Use the project’s agent identifier consistently.

```sh
ml db status --json
ml experiments --limit 10 --json
ml leaderboard NAME --json
ml findings NAME --include-failures --json
```

If that file has `segments`, which are named parts of the rows, run `ml segments NAME --json` to see where the leaders are weak, and `ml segments NAME --entry RUN_ID --json` for every metric of one entry. `best` and `tied` compare the entries within one column and ignore the gates. Check the `rows` of a segment before you read much into its value. The command trains nothing, but it saves the scores that are missing. Report the entries in `not_scored` with their reasons.

Use ml experiment EXPERIMENT --json to inspect relevant experiments, including open work, conclusions and next steps. Reuse an open experiment ID only for the same question. For a new question choose a new ID and state the hypothesis. Check the experiment's remaining attempts, test allowance and time window alongside the leaderboard budget.

A new board has no stored attempts, so ml leaderboard and ml findings answer "Unknown leaderboard". Then identify the reference train recipe in YAML. Otherwise pin the eligible leader and baseline by run ID. Include failed and retried attempts when calculating the remaining budget. Report a specific hypothesis, permitted change, comparison and stop condition before proposing a run.
