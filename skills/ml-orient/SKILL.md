---
name: ml-orient
description: Plan a machine-learning-lib experiment from a project leaderboard, recent attempts, budget and prior findings.
---

Read the selected ML_PROJECT guide, template and leaderboards/NAME.yaml. Check the reference, version, allowed variations, backend and budget. Use the project’s agent identifier consistently.

```sh
ml db status --json
ml leaderboard NAME --json
ml findings NAME --include-failures --json
```

For a new board with no stored attempts, identify the reference train recipe in YAML. Otherwise pin the eligible leader and baseline by run ID. Include failed and retried attempts when calculating the remaining budget. Report a specific hypothesis, permitted change, comparison and stop condition before proposing a run.
