# How to check a simulated excavation

A bucket can release the right mass while dropping it in the wrong place. Track the material through pickup, flight and landing, and challenge the measurements with a known error. Judge the job separately. A driver that stops halfway through a dump can produce a valid physics recording of an unfinished job.

## Choose a check

```mermaid
flowchart TD
    Edit[Change to the simulator or a driver] --> Unit[Run affected tests and reproduce the original fault]
    Unit --> CI[Every push · CPU suite and coarse replay]
    CI --> Change{What changed?}
    Change -->|Physics or observations| Candidate[Working grid, finer timestep and affected devices]
    Candidate --> Spatial{Contact or soil transport?}
    Spatial -->|Yes| Patch[12.5 mm local reference and shifted catches]
    Spatial -->|No| Review
    Patch --> Review[Independent replay and challenge]
    Change -->|Scenario or driver| Campaign[Matched validation jobs and new seeds]
    Campaign --> Trace[Record disputed trials and claimed finishes]
    Trace --> Review
    Review --> Evidence{All required evidence present?}
    Evidence -->|No| Missing[Incomplete · run the missing comparison]
    Evidence -->|Yes| Checks{Do the physical checks agree?}
    Checks -->|No or uncertain| Repro[Keep the failing input and isolate the first disagreement]
    Repro --> Unit
    Checks -->|Yes| Score[Judge the job and any finish claim]
```

Apply both branches when a change affects both. Before qualifying a simulator for a new driver, repeat the campaign on the selected simulator revision. Hold test sites back until the driver and criteria are fixed. These checks cover measured operating conditions. They cannot establish accuracy on an arbitrary site.

## Run a batch

Start on a clean revision. Use a separate directory outside the checkout for each command. Install the GPU extra for CUDA. Use `--device cpu` for the CPU path.

```sh
python -m pip install -e ".[dev]"
python -m hma.world.qualify ../quick --profile smoke
python -m hma.world.qualify ../candidate --profile candidate --device cuda:0
python -m hma.world.refinement > ../patch.json
python -m hma.world.paths --jobs 8 > ../paths.json
python -m hma.world.qualify ../movement --profile campaign --device cuda:0
```

| When | Evidence | What it can decide |
| --- | --- | --- |
| Editing or reproducing a defect | Affected tests and the optional 100 mm smoke run | Does a small control still fail for the right reason? |
| Every push | CPU suite, including a complete 72 s reference at 100 mm and damaged recordings | Have events, invariants or rejection paths regressed? |
| Simulation PR | Candidate at 25 mm and 256, 512 and 1,024 Hz, plus 50 mm at 256 Hz. Interrupted trial at 25 and 50 mm | Are both passes and a different driver stable under refinement? |
| Contact or discharge change | Local patches from 100 to 12.5 mm, narrow receivers, rotating pours and camera views | Does the result depend on column boundaries, orientation or outlet sampling? |
| Runs with the same commands disagree, or soil contact changes | [Fixed bucket paths](#separate-the-path-from-the-soil) from 100 to 12.5 mm and 256 to 1,024 Hz | Did the soil calculation change the result, or did the bucket go somewhere else? |
| Camera, depth or map change | [Cut, raised and parked surveys](vision.md#run-the-comparison) on training sites, with the OpenGL tests enabled | Does the map follow real change, ignore no change and admit what it cannot see? |
| Before changing the driver, scoring rule or accepted simulation | Six validation sites crossed with six uniform soils at 100 mm. Repeat flagged cases at working resolution | Can a change of site, material or command expose a fault? |

The smoke and candidate runs use two drivers. The reference follows a known schedule. The [second driver](../src/hma/world/challenge.py) pauses a draw, reverses briefly, waits for measured swing position and interrupts its pour using joint readings. It sees only the assignment and instruments. It must leave mass both in the bucket and in flight. Its motion need not visit particular stages. Neither driver learns.

Every reference case includes isolated [exchange checks](../src/hma/world/exchanges.py). They reconstruct pickup, storage, release, side spill, flight and impact separately. A missing recoil, a one-step velocity kick and a spatially collapsed pour must be detected. The 120 kg stationary pour uses a 100 mm catch across an 850 mm opening. A uniform sheet predicts 14.12 kg fully inside and 7.06 kg at the edge. Scan the opening in 0.1 mm increments. The sampling budget is 1.5 kg at 256 and 512 Hz and 0.5 kg at 1,024 Hz, roughly three to six individual packet masses at those rates. This checks quadrature of the stipulated distribution. It does not measure real grain dispersion.

For both drivers the runner collapses the fullest airborne frame in memory while preserving its mass. It requires the replay check to name that frame. The original archive stays unchanged. New recordings identify packets by storage slot. For each packet present at both ends of a 1/32 s interval, require unchanged mass and ballistic position and velocity within 10 micrometres and 10 micrometres/s. These are rounding allowances. The verifier also limits new airborne mass to recorded release. For a disappearing packet, bound the swept path against the higher of the two recorded surfaces with one cell of vertical allowance. Require soil gain within 0.85 m of the projected landing points to account for at least 90% of the landed mass.

A packet can land in the same cell the bucket cuts during that interval. Full recordings store the mass actually cut from each affected column, including cells with zero net change. Add that mass back to the signed, compaction-corrected change in the same column before summing positive gains. For example, a 1 kg deposit followed by 1.5 kg of cutting leaves a 0.5 kg loss and accounts for 1 kg of landing. A cut elsewhere cannot supply that evidence. For older recordings only the net change is available. Re-record an ambiguous overlap before qualifying it.

Allow movement only within reach of the tracks, bucket, impact spread or a pre-existing slope that could relax in one frame. For slope movement outside those sources, require the surface to stay within the previous neighbourhood’s height range. Groups of changed patches isolated from all sources must conserve mass separately.

The bucket can push soil across the receiving boundary without lifting it, so net delivery can exceed cumulative pickup. A gain near the tracks and an equal loss several metres away near the bucket need evidence of a transfer between them.

For both reference and trial recordings with packet slots, check the change in each frame before advancing to the next. A missing deposit can disappear from the final error when a later update restores the column. The [missing-deposit test](../tests/test_world_verify.py) requires a failure at both the omission and the restoration.

Add back pickup at its recorded columns and subtract landings at the projected packet positions. Assign releases that land between samples to the lip, and use the lip for pickup if the recording lacks pickup columns. Sum these contributions per column.

Group the changes into square blocks rounded up to cover the longest sideways push (300 mm plus a quarter of the 850 mm opening). Join blocks that share a side or corner. Each group must balance within 0.00001 m of summed column height, the same allowance as for isolated slopes.

Even a small spill can link two blocks. In every frame, join individual changed columns that share a side or corner. For each group, expand its bounding rectangle by one push in each direction. The group's imbalance cannot exceed the sum of absolute changes in other columns inside this rectangle, plus the same rounding allowance. A lip adjustment can also exchange mass with columns within 0.85 m of the lip.

Check the blocks again without groups that already balance. Set aside each balanced group containing a projected landing or a release deposited at the lip. Set aside the other balanced groups only if their absolute errors together fit the allowance. An inferred pickup at the lip shares that budget because its actual columns are unknown. Settling soil can pass through a group that balances, so this last check allows 1 g in total to move between the remaining sets of blocks in each frame.

A track can press an entire column without changing the order of its contact cells. Replay checks any change in their relative heights against the previous surface and the reach of the steel, landings and nearby slides. This can reject an unexplained height exchange even when it preserves mass. Near moving soil, more than one change can fit those bounds. Replay cannot recover every contact between frames.

These checks do not identify individual transfers. Changes inside a connected group, near simultaneous movements of comparable mass or between samples can be indistinguishable from local redistribution. If a check fails, replay withholds completion and reports the original flag as `monitor.recorded_complete`.

For [trial recordings](trials.md#run-the-same-site-twice), check the original batch status and scoring rule separately from the replay verdict. The rule covers completion limits. Keep the producer revision for the physical checks. Change `scoring.RULE_ID` when the scoring logic changes. Numeric limits and units are compared directly.

Recorded hydraulic, work, resistance and tilt extrema must cover the samples retained at decision times. Older recordings lack velocities and retain only a partial three-frame check.

Read the JSON status before using the numbers. `failed` means a check failed, `inspect` withholds acceptance for contact review and `incomplete` means required evidence is missing or inconsistent. All three exit unsuccessfully. A comparison outside tolerance calls for investigation. In the patch report inspect `failures` by case and cell size, including coarse grids. A successful command alone does not qualify every grid. In the campaign inspect each job's `complete`, `timeout` and `false_finish` separately. A valid unfinished job is an ordinary outcome.

### Separate the path from the soil

Two runs of the same commands at different cell sizes or timesteps differ for two reasons. The soil is calculated differently, and its reaction sends the bucket somewhere else. `hma.world.paths` moves the bucket along one fixed path through level sand, with every soil exchange active and no machine to push back. What remains is the soil calculation.

The three written paths cover entry, level carry, lift and level dump, a 250 mm sideways push, and a steep loosening pass followed by a deeper cut. Each runs aligned with the grid and turned 30° between cells. The reference is 12.5 mm at 1,024 Hz. The report gives cut and held soil at matching times, soil raised above grade, ridge height, ground shape on 100 mm squares, work, peak force and mass balance after each stage. Loads and work flag above 10% and peak force above 20% of the reference in that stage. A stage worth less than a quarter of the path's largest value is measured against that quarter. Cut and held soil also flag when they differ by more than 10% of their largest value at any moment.

To explain runs that disagree, record the same commands at each setting with the finest first, then follow every recorded path at every setting. The soil comes from the recording. Here the reference is 25 mm at 1,024 Hz on the same path.

```sh
python -c "from hma.world.dig import Dig; Dig(hz=1024, dx=0.025).record('../fine.npz')"
python -c "from hma.world.dig import Dig; Dig(hz=256, dx=0.1).record('../coarse.npz')"
python -m hma.world.paths --recording ../fine.npz ../coarse.npz --jobs 8 > ../paths.json
```

`commanded` holds each machine's own loads and the distance of its lip from the first machine's, both at the same time and to the nearest point on that path. A path followed at the setting it was recorded at must return that machine's own load within 1%, or the report flags it. If it does not, nothing else in the report means much. Otherwise compare paths at one setting for the effect of the path, and settings on one path for the effect of the soil calculation.

On sand, 25 mm cells were compared at 256 Hz and 50 and 100 mm cells at all three timesteps. On 25 and 50 mm cells, cut and held loads stayed within 1% of the reference, steel work within 6% and peak force within 7%. At 100 mm, cut stayed within 2%, held loads within 4%, steel work within 7% and peak force within 13%. Every stage passed on all three grids. The steel, sliding soil and landings share [contact cells](world.md) on 100 and 50 mm columns. Before they did, steel work and peak force at 100 mm reached about twice the reference. In a dig recorded before the valves were metered for the speed the piston reaches, all of the first-pass spread came from the path. In the second pass, 100 mm cells held 49 kg less than 25 mm at 1,024 Hz. Between 32 and 35 kg of that came through the path and the rest through the soil calculation.

A fixed path cannot show whether a machine could follow it. The reference is a finer calculation of the same model, not a measurement of sand. Recordings hold 32 poses a second, joined by smooth curves, so faster chatter is lost.

### Reproduce a disagreement

Each completed case gets a JSON report beside its compressed archive. Rerun the same command to reuse completed cases. The runner checks revision, code digest, package versions, settings, result digest and file digests. It also checks `assets_sha256` for the names and bytes of the machine's OBJ and XML files. A source or asset change during measurement invalidates the case.

Before measurement the runner creates a `.attempt` file with the run identity. It removes that file only after writing the completed report. If the case fails before then, the file keeps the reason and takes precedence over any partial output. On resume, an execution failure still counts as `failed`. An interrupted case or missing evidence counts as `incomplete`. A file with only the run identity can mean the case is still running or the process stopped before recording a cause. Preserve that directory and use a new one for a retry.

Before writing or reusing a report, the runner compiles the machine at the case's grid spacing and timestep. Its signature must match the verified recording or every command archive in a campaign case. Keep older reports without an asset digest and unfinished archives for inspection. Use a fresh output directory to qualify them again. Digests detect accidental changes. They cannot authenticate the producer.

Keep the accepted recordings, compact reports and smallest failing inputs. Retain the raw failure until a smaller reproduction gives the same error. Share the same read-only files for review. Keep campaign inputs by default and enable full state recording only for selected cases. After checking reproducibility, remove disposable repeats and rendered views that can be regenerated. Never put run directories in the checkout.

## Record once, replay independently

The test suite runs a 72 s CPU dig on 100 mm cells, replays both passes and checks isolated faults in motion, contact, pickup, delivery and stopping. It runs on every branch push through the existing CI job. The coarse run checks events and accounting. It cannot establish convergence.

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

The report identifies the exact recording by SHA-256. Keep it with the producing revision, device, package versions, settings and commands. The archive stores the model signature, commands, device and versions. The model signature identifies machine geometry and dynamics. The source digest covers Python files in the world and machine packages. Create a fresh recording after changing that code.

Use the same commands and material for the previous accepted case and a finer integration step. For example, on CUDA run the following from the project root.

```sh
python -c "from hma.world.dig import Dig; Dig(hz=1024, dx=0.025).record('../fine.npz')"
python -m hma.world.verify ../candidate.npz --reference ../fine.npz
python -m hma.world.verify ../candidate.npz --reference ../accepted.npz
```

The verifier reads every recorded mass update. The following checks apply to this script.

- Both tracks must remain loaded after settling. While parked, the base must stay within 50 mm of its start.
- Compare each pose step with the average velocity over the frame, which the recorder sums from the solver's velocity at every physics step. The solver moves each position by velocity times timestep, so only rounding may separate them. Allow half a unit of rounding per physics step at the precision of the recording device, scaled by the position or 1, whichever is larger. A recording from the graphics card with the machine 5 m from the centre may differ by 2.4 micrometres in a frame. A turn also depends on the order of its parts. For the base, allow 4 units of rounding per physics step and a quarter of the square of the angle swept in the frame, at 0.01 rad/s above the fastest recorded rate. Flag any larger step, or 50 mm or 0.05 rad accumulated. At a steady speed the card can round every step the same way, and by more the further a roller has turned. For the rollers, also apply the average velocity one physics step at a time at the recording's precision, and accumulate the smaller of the two differences, or nothing if they have opposite signs. The average of the velocities at the two frame ends must also match each step within 10 mm or 0.01 rad. Older recordings hold only those velocities, so their accumulated difference is held to 50 mm or 0.05 rad as well. It grows with the length of a sound dig, so a long older recording can fail without a fault. During the straight drive, each belt must travel within 300 mm of the base.
- Only entry, draw, curl and lift may increase the cut. When it increases, check the recorded pickup columns and the independent ground loss within 850 mm of the previous lip centre. Where a landing covers a loss, credit at most the nearby vanished packet mass and the amount obscured in the pickup columns. Side spill can also land in the frame it is cut, before any packet is recorded. The inventory gives its mass. Credit it only in columns it could reach from the two sides of the lip, on the outer side, within the 300 mm spread, and only if soil the lip crossed could supply the pickup, by the rebuilt samples below. The 850 mm radius covers half the lip, nominal soil runout and a coarse cell. Local measurements must account for at least 90% of the removal, allowing for simultaneous redistribution. At least one end of the frame interval must put the tip within 10 mm of that surface or below it. Otherwise soil standing inside the cells the lip crossed must explain the pickup. That soil is rebuilt from the lip path and is not exact, so up to 50 g may stay unexplained in a frame and 1 kg in the whole recording. A column that exceeds either limit explains nothing afterwards. A cell on the edge of a trench can be part wall, so its mean can lie well below soil that is still standing. When the tip is higher than the mean allows, rebuild the samples in each cut column from the lip path and the recorded pickup. A frame shows where the lip ended, but the cutter last saw it one physics step earlier. At a creep the bucket chatters by up to about 0.3 mm from step to step, so that earlier pose can be further forward. Work it out from the recorded velocity, and let either pose reach a sample. Ignore it more than 1 mm from the frame's end, so a false velocity cannot put a hovering lip in the soil. Decide which samples the lip crossed by the cutter's own edge rules, with no sideways allowance. Accept the cut only if those samples stood high enough to supply all of it, within the same 10 mm and the allowance above. Pickup can arrive after the lip has passed. An earlier crossing therefore still counts, but only while the lip keeps moving forward, only if the frame began within one forecast strip of the crossing, and only back to the frame of the last recorded pickup. It supplies what stood there when the lip passed. Soil that arrives later raises the ground, not the credit. Once a crossing no longer counts, hold every sample it covered to the lip's height there, so an earlier pickup recorded too small cannot leave soil standing. One case stays open: a lip that lifts while still moving forward can claim an earlier shave, up to one strip plus one frame's movement away. A lip creeping forward by tiny amounts can keep a claim for up to one strip and 64 frames (2 s). A cell with more recorded pickup than its samples or its depth of soil could supply, beyond that allowance, cannot explain a later cut, and stays refused for the rest of the job. The check can also refuse a real cut. Between frames the lip can bend sideways by up to 0.2 mm, so it can take a sample just past the end of the straight line. A new recording with contact cells records 64 lip samples per column, 16 per quadrant. The reach for delayed pickup is half a column in this case. On finer grids and in older recordings without this count it is a full column, with 16 samples. The cutter keeps a pending cut through a stop, but the check drops the claim. Either can cause a false alarm then or later in the same cells. Long jobs carry more of this risk. Recordings without pickup columns cannot be rebuilt and still fail.
- Follow the teeth through both entries and measure all three runners, the shell and both cheeks against the bed from entry through lift. The median vertical tool force in each swing must match the carried weight within 5% plus 1 N.
- The bucket must reach the receiving side. At each release the mass in flight within 600 mm of the lip must cover the amount released in that frame. No airborne packet may lie more than the width of a [contact cell](world.md) below the one under it during the dump. Nor may one vanish more than that width above every contact cell it passed in its last frame. Older recordings hold only whole columns, so there the width is that of a column. Allow flight to finish during retraction. A nonadhesive load must empty. Sticky material can leave residue.
- The machine must advance 7 m before braking, cover more than 7.5 m in total and stop. Displacement must agree with integrated replay velocity within 50 mm per axis throughout travel.

A nonzero exit indicates a failed check or an invalid input. Investigate changes above 10% in either carry, total cut or positive motor work and above 20% in peak resistance. The interrupted trial compares released and retained mass separately. Compare an intentional change against the finer run before accepting a new baseline. Never overwrite the failing evidence to obtain a pass.

New recordings set `resistance_includes_weight` to false. Replay keeps the original `peak_resistance_n` and reports the flag as true for recordings with a peak but no flag. The earliest recordings lack both force and work measurements. Reference comparisons reject peaks measured under different definitions. To compare with a new run, record the reference again. A same-device rerun of an old trial can differ in the summary even if every recorded pose agrees.

When `inspect_wall` is true, inspect the reported frames and nearby frames at quarter speed. Compare the nearest-cell peak at `nearest_frame` with the interpolated peak at `depth_frame`. The fraction counts mesh vertices at the peak interpolated depth, without weighting by area. At a sharp edge, an isolated vertex can lie below a high neighbour. Check whether a steel face crosses intact material without moving it or meeting resistance. A warning needs a recorded explanation or a fix.

## Compare a rewrite on the graphics card

A rewrite that should change nothing can pass every comparison on the processor and still dig differently on the graphics card. Compare it there too.

One rewrite of the cutting kernel passed the test suite on the processor and gave byte-identical recordings there. On the card, a clay dig on 50 mm cells matched the original until frame 62. There it had 13 packets of loose soil where the original had 7. The extra ones weighed about 1e-20 kg.

The bucket had kept everything it cut, so the spill should have been exactly zero. The kernel worked it out like this:

```python
captured = min(kg_per_m * scoop, room)
spill = cut * kg_per_m - captured
```

With `scoop` equal to `cut` and room to spare, both sides are the same product rounded the same way. A compiler may instead fuse the multiplication and the subtraction into one operation that rounds once, at the end. The exact product then meets the rounded one, and their difference is the rounding error. Its size fits what the packets weighed, though the compiled code was not inspected. Moving `kg_per_m` from a kernel argument into a struct was enough to set it off.

The cutting kernel no longer leaves this to the compiler. `_share` in `cutting.py` sets the spill to zero whenever the whole cut entered the bucket and there was room for it. A test checks this on random cuts, on the processor and on the card.

To check a rewrite:

- Run the original twice on the card first. If its two runs match byte for byte, any difference in the rewrite comes from the code and not from the order in which the card did the work.
- Compare the ground, packets and bucket load after every frame, then look at the first frame that differs. Totals hide a difference this small.
- Compare structs field by field. The unused bytes between fields can differ when every value matches.
- Dig sand, clay and gravel, on more than one cell size, with one site and with many.
- Where a result must be exactly zero, set it to zero when the condition holds. Don't count on two rounded numbers cancelling.

## Independent review

Use two independent reviewers from different model families, on routine PRs and physics milestones alike. Nobody reviews their own work. If the builder was a model, a fresh session of it can take one seat because the other family fills the second. Give each a clean context, the same revision, raw recording, intended task and resource limits. Withhold the PR narrative, suspected faults, computed scores and other verdicts until each has written a first assessment. Share the raw evidence read-only. If you remove the summary from a review copy, provide separate command inputs for solver checks. The copy alone cannot pass verification. Each reviewer should run their own replay and choose their own challenge.

> Does the machine accomplish the stated task in a physically plausible way? Replay the supplied recording. Inspect the motion and independently reconstruct at least one result from raw states. Choose and test a change of conditions that could disprove your conclusion. Report the revision and recording digest, the frame or input you checked, predicted and observed quantities with units, a reproducible failure if any, your verdict and what you could not check.

Collect the independent observations before comparing them. Then review the diff and the tests. One reproducible violation outweighs several approvals. Resolve disagreements with a matched control or a smaller experiment. Recheck the fix and its original failure on the candidate. A missing reviewer, unavailable device or unperformed comparison must be named. Never count an unavailable check as a pass.

## Decide whether to land

The [design limits](../design/direction.md) apply even if the replay command succeeds. A 32 Hz recording contains only the last hydraulic sample of each frame. It cannot establish substep energy conservation, clearance between frames or independence after a partial reset. Use the focused tests and per-step measurements for those claims. Run the full suite with `HMA_TEST_CUDA=1` for GPU changes. Repeat the affected soil, grid, timestep and control comparisons. Use the [world guide](world.md) for units and model limits.

Report the revision, digest, measured outcomes, independent challenges and remaining limits in the PR. Hold the change for unexplained energy or mass creation, impossible contact, lost events, or missing required evidence. Preserve a minimal reproduction for a confirmed defect. The same procedure can be run on demand between features.
