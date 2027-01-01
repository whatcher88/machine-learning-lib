---
name: ml-dashboard
description: Build, refresh or check the local HTML leaderboard page that machine-learning-lib makes from Weights & Biases. Use after new runs, findings or conclusions, when a run is missing from the page, or to find experiments that nobody has concluded.
---

W&B is the database and the page is a snapshot of it. It never updates by itself. Works for any project whose mlproject.yaml has a tracking section. If that section is missing, say so and stop: turning tracking on sends results outside the computer, so it is the user's decision.

1. Check what W&B does not have yet. When several models share one mlproject.yaml, repeat this for each model with --project FOLDER/MODEL. Results kept in another database file, such as a pilot's, need their own check.

```sh
ml db status --json
```

never_sent lists the runs, findings and conclusions that were never sent. pending_publications lists the ones that W&B has not confirmed. Either can have scores by segment: never_sent lists them under segments with the run_id to publish, and their pending receipt has it as source_run_id, not run_id. Publishing a run sends them too. Show the user the count and the W&B project, and send them only if the user already authorized it. Runs include column names and findings include text. Repeating a command never makes a second copy.

```sh
ml publish RUN_ID --json
ml publish RUN_ID --finding-id FINDING_ID --json
ml publish --experiment-id EXPERIMENT --json
```

A first answer of pending is normal, because W&B needs about a minute. Repeat it once after that. Stop on disputed and report the ID.

2. Build the page. Use --project FOLDER for a shared settings file. Add --open only if the user wants to see it now.

```sh
ml dashboard --json
```

3. Check the answer before reporting success. For each project, the runs of all its leaderboards together should match ml runs --limit 1000 --json. A null name holds the runs without a leaderboard. Read warnings. A run that finished in the last minute can still show as running, so build again. other_runs counts runs that this library did not send, which the page leaves out.

4. Look for experiments without an answer.

```sh
ml experiments --status open --json
ml experiment EXPERIMENT --json
```

An open experiment with finished runs needs a review, not an automatic text. Read its scores, folds and task results with ml-results, then propose a finding or conclusion in the user's language that cites run IDs and measured values. Say when the gap is too small to decide. After the user approves the text, record it with ml-report and build the page again. Leave an experiment open if work on it continues.

Return the page's path, the number of runs per leaderboard, what is still missing in W&B and which experiments have no conclusion. The page contains column names and findings. Keep it out of Git and do not upload or publish it. Do not edit the HTML by hand, because the next build replaces it.
