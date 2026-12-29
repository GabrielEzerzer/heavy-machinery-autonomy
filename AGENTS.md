# Working in this repository

Start with [follow one excavation](src/hma/README.md) to find the code behind a signal, and the [world guide](docs/world.md) to run it.

## What belongs on main

Main holds the code in use, the checks and benchmarks we will run again, and cheap tests for behaviour that could plausibly break. Instructions belong in the document that already covers the subject.

One-off probes and approaches that failed stay on their own `experiment/` branch. Push it before removing the local copy and never delete it. Merge a win from a copy, because merging can delete the branch. Put the result in the issue for that question, with the revision, the command and what it ruled out, so nobody repeats it. Commit before any run you will cite. Keep recordings and other large files outside the checkout and give their digest in the issue.

When new code replaces old, first show that it covers what the old code did. Then remove the old code, its tests and its docs in the same pull request. Give each check one documented command.

A substantial pull request says what it reuses, what it replaces or removes, when any temporary code goes, the net change in lines and which behaviour its checks cover. Where speed matters, give the time of a representative run.

## Simulation changes

Follow [physical verification](docs/verification.md) for every simulation feature and before landing a PR. Record the candidate and replay it independently. Give fresh reviewers the blind brief before sharing the explanation or other verdicts. Use two reviewers from different model families, on physics milestones too. Each starts with fresh context, and nobody reviews their own work.

Run the CPU replay in the test suite. For simulation changes, also check the working resolution, a finer reference and the affected device paths. Include the revision, replay digest, findings, limits and anything untested in the PR. Treat a missing check as incomplete. Reproduce failures, fix the cause and repeat the affected checks before merge.
