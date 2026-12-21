# Simulation changes

Follow [physical verification](docs/verification.md) for every simulation feature and before landing a PR. Record the candidate and replay it independently. Give fresh reviewers the blind brief before sharing the explanation or other verdicts. Use two different model families for routine work and three for physics milestones, one reviewer per family. An author cannot review their own work.

Run the CPU replay in the test suite. For simulation changes, also check the working resolution, a finer reference and the affected device paths. Include the revision, replay digest, findings, limits and anything untested in the PR. Treat a missing check as incomplete. Reproduce failures, fix the cause and repeat the affected checks before merge.
