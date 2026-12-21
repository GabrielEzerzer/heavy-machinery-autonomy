# How to check a simulated excavation

Could the same apparent result come from an impossible motion? Check both the recorded motion and the physical exchanges that produced it. A correct mass total alone cannot tell whether the bucket passed through steel or soil.

## Record once, replay independently

The test suite runs a 72 s CPU dig on 100 mm cells, replays both passes and challenges the result with a damaged load trace. It runs on every branch push through the existing CI job. The coarse run checks events and accounting. It cannot establish convergence.

```sh
python -m pip install -e ".[dev]"
python -m pytest -q tests/test_world_verify.py
```

For each simulation feature and before merging a simulation change, start on the clean candidate revision. Run the normal 25 mm, 256 Hz case and use a new filename. The commands below use the CPU. Install the GPU extra and substitute `cuda:0` for the accelerated run. The report and the viewer can also be used separately on any current two-pass recording.

```sh
git rev-parse HEAD
python -m hma.world --scene dig --device cpu --record ../candidate.npz
python -m hma.world.verify ../candidate.npz
python -m hma.world --scene dig --replay ../candidate.npz
```

The report identifies the exact recording by SHA-256. Keep it with the producing revision, device, package versions, settings and commands. The archive stores the model signature, commands, device and versions. The signature identifies the machine geometry and dynamics parameters. It does not identify the contact code. Create a fresh recording after changing that code.

Use the same commands and material for the previous accepted case and a finer integration step. For example, on CUDA run the following from the project root.

```sh
python -c "from hma.world.dig import Dig; Dig(hz=1024, dx=0.025).record('../fine.npz')"
python -m hma.world.verify ../candidate.npz --reference ../fine.npz
python -m hma.world.verify ../candidate.npz --reference ../accepted.npz
```

The verifier reads every mass update. The following checks apply to this script.

- Both tracks must remain loaded after settling. While parked, the base must stay within 50 mm of its start.
- Compare pose increments with the trapezoidal integral of recorded velocities. Flag a discrepancy over 10 mm or 0.01 rad in one frame, or 50 mm or 0.05 rad accumulated. During the straight drive, each belt must travel within 300 mm of the base.
- Only entry, draw, curl and lift may increase the cut. When it increases, check the columns that lost mass within 850 mm of the previous lip centre. This covers half the lip, nominal soil runout and a coarse cell. They must account for at least 90% of the removal, allowing for simultaneous redistribution. At least one end of the frame interval must put the tip within 10 mm of that surface or below it.
- Follow the teeth through both entries and measure all three runners, the shell and both cheeks against the bed from entry through lift. The median vertical tool force in each swing must match the carried weight within 5% plus 1 N.
- The bucket must reach the receiving side. At each release the mass in flight within 600 mm of the lip must cover the amount released in that frame. No airborne packet may lie more than one cell width underground during the dump. Allow flight to finish during retraction. A nonadhesive load must empty. Sticky material can leave residue.
- The machine must advance 7 m before braking, cover more than 7.5 m in total and stop. Displacement must agree with integrated replay velocity within 50 mm per axis throughout travel.

A nonzero exit indicates a failed check or an invalid input. A change over 10% in either carry or the total cut requires investigation. Compare an intentional change against the finer run before accepting a new baseline. Never overwrite the failing evidence to obtain a pass.

When `inspect_wall` is true, inspect the reported frames and nearby frames at quarter speed. Compare the nearest-column peak at `nearest_frame` with the interpolated peak at `depth_frame`. The fraction counts mesh vertices at the peak interpolated depth, without weighting by area. At a sharp edge, an isolated vertex can lie below a high neighbour. Check whether a steel face crosses intact material without moving it or meeting resistance. A warning needs a recorded explanation or a fix.

## Independent review

Use two independent reviewers from different model families on routine PRs. Use three families on physics milestones, one reviewer each. Keep builders out of the reviewer pool. Give each a clean context, the same revision, raw recording, intended task and resource limits. Withhold the PR narrative, suspected faults, computed scores and other verdicts until each has written a first assessment. Share the raw evidence read-only. Each reviewer should run their own replay and choose their own challenge.

> Does the machine accomplish the stated task in a physically plausible way? Replay the supplied recording. Inspect the motion and independently reconstruct at least one result from raw states. Choose and test a change of conditions that could disprove your conclusion. Report the revision and recording digest, the frame or input you checked, predicted and observed quantities with units, a reproducible failure if any, your verdict and what you could not check.

Collect the independent observations before comparing them. Then review the diff and the tests. One reproducible violation outweighs several approvals. Resolve disagreements with a matched control or a smaller experiment. Recheck the fix and its original failure on the candidate. A missing reviewer, unavailable device or unperformed comparison must be named. Never count an unavailable check as a pass.

## Decide whether to land

The [design limits](../design/direction.md) apply even if the replay command succeeds. A 32 Hz recording contains only the last hydraulic sample of each frame. It cannot establish substep energy conservation, clearance between frames or independence after a partial reset. Use the focused tests and per-step measurements for those claims. Run the full suite with `HMA_TEST_CUDA=1` for GPU changes. Repeat the affected soil, grid, timestep and control comparisons. Use the [world guide](world.md) for units and model limits.

Report the revision, digest, measured outcomes, independent challenges and remaining limits in the PR. Hold the change for unexplained energy or mass creation, impossible contact, lost events, or missing required evidence. Preserve a minimal reproduction for a confirmed defect. The same procedure can be run on demand between features.
