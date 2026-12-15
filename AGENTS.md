# Pull requests

Target `main`, the repository’s default branch, unless the user explicitly requests a different target. Check the base on GitHub after opening a PR and include it in the handoff.

For [parallel work](docs/implementation.md#parallel-work-after-the-first-local-run), land shared prerequisites on `main` first. Sessions can work from a common commit while the prerequisite PR is pending. Before opening dependent PRs, update each branch against `origin/main` and verify that its diff contains only its own assignment.
