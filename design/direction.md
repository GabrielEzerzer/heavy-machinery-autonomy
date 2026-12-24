# V2 · Autonomous earthmoving in simulation

Give an excavator a target surface, a work boundary and a destination for displaced material. It must finish the job on an unfamiliar site without an operator choosing its moves. A trench has to reach the specified depth along its length. A truck has to receive the requested material. Grading has to leave the specified surface.

These are design goals. [V1](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/blob/v1.0.0/docs/results.md) measured propping and turning in simulation. Nothing here establishes performance or safety on a real excavator.

Physical and mathematical correctness comes first, followed by autonomy, local computing performance, scientific understanding and presentation. Suspended loads are outside the scope of V2.

## Trace a missed trench

A driver can exhaust its commands, leave a ridge and claim a finish. Start with [what it saw](#what-the-driver-can-see), follow [what moved](#where-the-soil-goes), then [test the claim](#what-the-recording-proves). The [source guide](../src/hma/README.md) links each step to its tests.

### Which code defines the machine?

```mermaid
flowchart LR
    Data["machine · ratings and kinematics"] --> World["world · excavation"]
    Mesh["machine · assets and mass"] --> World
    World --> Chart["stability.chart"]
```

[Joint geometry](../src/hma/machine/kinematics.py), [swing ratings](../src/hma/machine/cylinders.py), [lift ratings](../src/hma/machine/statics.py) and [assets with attribution](../src/hma/machine/assets/) belong to the machine. The world uses them in [articulation](../src/hma/world/articulation.py), [transmission](../src/hma/world/transmission.py) and the [lift chart](../src/hma/world/stability.py). Check the [support lines](../tests/test_world_stability.py) and [digging forces](../tests/test_machine_cylinders.py) after a rating change.

The propping and turning study, with its own hydraulics, training and instruction parser, is kept at [v1.0.0](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/tree/v1.0.0). Nothing here depends on it.

### What the driver can see

```mermaid
flowchart TD
    Job["Scenario"] -->|specification| Driver
    Job -->|bed and material| World["Trials"]
    World -->|instruments and optional RGB-D| Driver
    Driver -->|six targets| Step["Trials.step"]
    Step -->|advance 1/32 s| World
    World -->|true state| Judge["Evaluator"]
    Driver -->|finish claim| Judge
```

[Scenario.specification](../src/hma/world/scenario.py) supplies dimensions, destination and tolerances. The [interrupted pour](../src/hma/world/challenge.py) uses the assignment and measured joints. Keep the seed, actual bed, poses and score on the evaluator side. [Trials.step](../src/hma/world/trials.py) accepts four joint targets in radians and two belt speeds in m/s every 1/32 s. Use a single site for variable stopping times because batches stop together.

For a late correction, check the source times first. Normally the [instrument packet](../src/hma/world/sensors.py) arrives one tick late and the [16 Hz camera](../src/hma/world/camera.py) delivers exposures two ticks late. Both hold the reset sample at startup. Compare `timestamp` with `camera_time_s` in the [sensor](../tests/test_world_sensors.py) and [image](../tests/test_world_camera.py) checks. State recordings omit images. The [survey](../docs/vision.md) saves delivered depth and rebuilds the ground from it. Recognising a missed cut from unfamiliar views remains unproven.

### Where the soil goes

```mermaid
flowchart TD
    Targets["Accepted targets"] --> CPU["CPU · Dig and Circuit"]
    Targets --> GPU["CUDA · Batch and device hydraulics"]
    CPU --> Motion["Pressures, forces and motion"]
    GPU --> Motion
    Motion --> Bed["Tracks and bucket against columns"]
    Bed -->|resistance and support| Motion
    Bed -->|pickup| Load["Carried load"]
    Load -->|weight and inertia| Motion
    Load -->|spill or pour| Flight["Airborne packets"]
    Flight -->|impact| Bed
    Bed -->|push and slope relaxation| Bed
```

On [CPU](../src/hma/world/dig.py), `Dig._cpu` applies terrain and [hydraulic forces](../src/hma/world/hydraulic.py) between the two halves of a MuJoCo step, then settles the circuit. A [CUDA batch](../src/hma/world/batch.py) uses [device hydraulics](../src/hma/world/gpu_hydraulic.py) and MuJoCo Warp. Both apply [terrain contact](../src/hma/world/terrain.py) and [monitor](../src/hma/world/monitor.py) substeps. Solvers can diverge. Compare [hydraulic work](../tests/test_world_hydraulic.py) and [independent worlds](../tests/test_world_batch.py) at matched settings. [Rigid hydraulic replay](../docs/world.md#reading-a-recording) can check every interval. Excavation replay retains only the last hydraulic sample per frame.

A ridge can come from a [push](../src/hma/world/shell.py) or a [landing](../src/hma/world/flight.py). Trace the [cut](../src/hma/world/cutting.py) into the [carried load](../src/hma/world/payload.py). [Compaction](../src/hma/world/footprint.py) can lower a surface without removing soil. The [physical checks](../docs/verification.md) cover selected motions. Machine reactions, hydraulic transients and soil response still need [independent measurements](#what-the-simulation-must-account-for).

### What the recording proves

```mermaid
flowchart TD
    Live["Trials.finish"] --> Score["Shared scoring rule"]
    Live --> Save["Trials.save_inputs"]
    Save --> Archive["Inputs and optional trace"]
    Archive -->|states| Verify["Offline event checks"]
    Verify --> Score
    Archive -->|commands| Repeat["Run solver again"]
    Repeat --> Compare["Same device? Compare channels"]
    Fault["Execution fault"] -->|save available inputs| Save
```

If the bucket tips but the receiving pile stays small, inspect `carried_kg` and `airborne_kg`. A ridge can block the outlet. Run `python -m pytest -q tests/test_world_cutting.py -k "buried_outlet or upward_release"` to compare blocked discharge with an upward launch.

1. **Did the job finish?** [Score](../src/hma/world/scoring.py) measures remaining soil, overdig and net delivery. In the [shallow-cell test](../tests/test_world_scoring.py), one missed cell fails a trench even within the total volume allowance.
2. **Does the recording support the result?** [Offline verification](../src/hma/world/verify.py) reconstructs events from [stored changes](../src/hma/world/recording.py) and uses the current live scoring code. Compare the recorded and current limits in `scoring`. This check cannot independently validate the rule. The [recording tests](../tests/test_world_recording.py) accept a valid trace of a false finish and reject a distant transfer that balances globally.
3. **Do the commands reproduce the states?** [Run the stored actions again](../docs/trials.md#run-the-same-site-twice). Look for `trace_compared: true` and `first_different_channel: null` in the [rerun](../src/hma/world/experiment.py). The [trial tests](../tests/test_world_trials.py) distinguish a command-only run from a recording with missing signals. Save inputs before reset. Check `original_attempt` for the batch outcome and any recorded cause. A rerun cannot recover a missing original score.
4. **Can a previous check be reused?** [Qualification](../src/hma/world/qualify.py) checks the machine assets and compiled model before reusing a report. The [resume tests](../tests/test_world_recording.py) change a mesh by 1 mm and interrupt a measurement. An [unfinished attempt](../docs/verification.md#reproduce-a-disagreement) keeps its failure reason when available and prevents a retry in the same directory.

When changing a capability, trace its callers and affected claims, update this map and run a control and a counterexample. Apply the [checks for that change](../docs/verification.md#choose-a-check). Before moving code, check source and asset coverage. The source digest visits only top-level Python files under `world` and `machine`.

## Who decides what happens next?

**Proposed planner and skills · pending design review**

```mermaid
flowchart TD
    Observe["Estimate terrain and pose"] --> Decide["Choose a view, move or cut"]
    Decide --> Act["Run or interrupt a skill"]
    Act --> Inspect["Inspect the changed site"]
    Inspect -->|uncertain or incomplete| Observe
    Inspect -->|enough evidence| Stop["Claim finish or report blocked"]
```

The [interrupted driver](../src/hma/world/challenge.py) exercises the command interface. It has no planner and does not read the [terrain map](../docs/vision.md). Testing the proposed loop would require a visible miss, the same miss hidden until a second view, and a blocked case in which retrying cannot help.

The job specifies the result in a site coordinate frame. The first experiment assumes surveyed markers visible to the camera. Test localisation without those markers separately. Start with a calibrated camera, joint and track encoders, hydraulic pressures and an inertial unit. Each observation carries a timestamp. Test stereo or lidar if one camera cannot resolve the geometry reliably.

Give the controller the job tolerances. Keep the simulator's true terrain, poses, soil properties, machine parameters, seed and verdict out of its inputs. An independent scorer can read them. Label any training or diagnostic run with privileged information and evaluate the final system without it.

The intended division has three parts. A policy trained locally completes the whole dig, carry and deposit inside an assigned patch. A planner for the machine chooses the patch, the standing position and the next view. A site coordinator assigns work and space between machines. Policies receive only what onboard sensors have delivered so far and the map built from it. All three run against the one monitored simulator described above. None has been demonstrated yet.

The design inside each part is open. Before implementation, compare an end-to-end learned policy with a planner that delegates skills to separate controllers. The proposed planner works as follows.

1. **Survey.** Estimate pose, terrain height, obstacles and clearance around the arm and counterweight. Record how recently each patch was seen and how uncertain it is. An unseen patch still needs inspection.
2. **Choose.** Compare reachable cuts, dump sites and standing positions. Account for travel, clearance, stability and a route out. Choose when to look again, turn the upper structure or move the tracks.
3. **Act.** Ask a controller to execute one skill. Return progress, a measured outcome or a reason to interrupt. A separate monitor can stop motion when operating limits are exceeded.
4. **Check.** Invalidate the affected map after each cut or deposit. Reobserve, compare the surface with the job and decide again. Bound retries. Report a blocked job separately from a completed one.

This division lets a conventional controller, a learned policy and a learned correction to a controller face the same job. The [excavation planning study](https://doi.org/10.1109/TFR.2024.3485037) and [bucket filling study](https://doi.org/10.1109/TFR.2024.3432508) provide comparisons for the two levels.

## First test of autonomy

Use a trench longer than the arm can reach from one position. Vary layouts and starting poses across seeds. Within each pair, keep the job and starting state fixed. Compare an unobstructed approach with a blocked one, a full cut with an unexpectedly shallow one, and a visible unfinished patch with the same patch hidden. Change one condition per pair and vary its position across seeds.

Require a detour, an extra cut or a new viewpoint only where the changed condition calls for it. Record the choices, action counts and time in both runs. Repeating every precaution in both runs fails to demonstrate adaptation. If all routes are blocked, the machine must stop within the retry limit and report the job blocked. A timeout or a false finish fails.

Start with simplified scoop outcomes to isolate planning. Compare a fixed sequence with the same planner under three information conditions. Full ground truth tests decisions with perfect information. Exact geometry limited to the field of view tests when to seek information. Sensor estimates add localisation and reconstruction errors. Only the last qualifies for the autonomy evaluation. Repeat with physical digging before making any claim about excavation.

## What the simulation must account for

- **Machine.** Check linkage geometry, cylinder work, pressure response, track slip and stability. Travel, swing and arm share one engine. Test simultaneous motion under load and refine the physics step until event outcomes are stable.
- **Soil.** A cut must resist the tool and change the terrain. Account for mass in the ground, bucket, spill and truck even when bulk density changes. Test sideways spill and a second pass over disturbed ground. [NASA's small-bin experiment](https://ntrs.nasa.gov/citations/20200003063) used a 21.6 cm bucket in lightly compacted GRC-3B lunar soil simulant. Hold out rake angles to test the force law. Full-scale construction soil needs separate evidence.
- **Compute.** Compare a local GPU implementation with an independent reference using the same commands and initial conditions. Measure short-term errors and compare event outcomes over longer runs. Track memory, complete training steps per second and time to a fixed skill level. Include sensors, resets, soil and learning updates.

## Rigid ground acceptance test

Drive with 250 kg fixed inside the bucket, brake, raise, slew a quarter turn and lower. Run the same targets on CPU and CUDA at 256 and 512 Hz. Compare the first second within 20 mm of base travel and one degree of joint rotation at equal times. Require motion of at least one metre, less than 10 mm/s of base speed before swinging, a final swing within two degrees and a drop of at least half a metre from the raised position. Both sides must carry load at rest. Check total resting support within 1% of weight. No part of the tool may touch the pad during this sequence.

Flag differences above 50 mm in brake travel, two degrees in final attitude or 10% in positive mechanical work between runs. Log slip separately from forward progress. In a separate locked-pose test, bracket the first loss of support against moments about the actual outer contact. Report the error against the intended edge as well. These are engineering checks on a simulated machine. They cannot establish a safe working load.

## Shared hydraulic power acceptance test

Keep the rigid-ground commands and the 250 and 2,600 kg point loads as comparisons. The heavier run is a deliberate failure test. Its previous lift time is not a target. Add concurrent travel, boom lift and swing. Compare separate, paired and simultaneous commands. Test both a straight drive and a turn, lower the shaft budget, change allocation priority and release one demand. Require competition to reduce at least one requested flow and change the corresponding motion. Check recovery after release.

Use the [ZX120 specification, printed pages 4–5](https://machineryline.info/img/pdf/2/0/1734418340714314963/KA-EN200ID_ZX120.pdf#page=3) for ratings. Neither main pump may exceed 105 L/min. The pair and auxiliaries must fit within 65 kW at rated speed. Use 34.3 MPa for attachment and travel, 32.3 MPa for swing. Distinguish assumptions about valve routing, displacement, efficiency and compliance from measurements. Check pressure, swept volume, relief, makeup and work on a cylinder independently before interpreting a whole cycle.

Account for energy at the shaft, in stored pressure, at the motors and in losses. Flag a cycle energy discrepancy above 2% of shaft input and report the worst shorter interval too. Require finite, bounded pressures, nonnegative losses and volume balance to within 1 mL over each run. Test fixed valve requests separately from target tracking. Apply the rigid-ground comparison limits to the ordinary run at 256 and 512 Hz on CPU and CUDA. Under overload compare the order of lift, stall and contact events, flagging event shifts over 0.1 s. Retain the failures. Check reset, independent instances and replay. Report timings and memory for the tested configuration.

## Two cuts on deformable ground

Keep the Phase 4 CPU reference and its acceptance limits. Move the entire control and physics step to the GPU before adding ground. Test fixed port requests separately from target tracking. Drive two worlds differently, clear one, then check the other against uninterrupted motion. Reject solver overflow, non-finite states and any contact with a hidden rigid floor.

Use one assumed dry material. Start with a loaded plate, a track and a straight cutting edge. Require support to settle within 1% of the weight on level soil, permanent settlement without loss of mass, traction opposing slip and cutting resistance opposing the cut. In the full test, dig, raise, swing, empty and return twice. Cross the disturbed ground. Require two measurable cuts and deposits, retained mass to reach the dump, and a response at the hydraulic ports compared with the same motion through air. Count material in the ground and bucket exactly once. Compare the net ground change with the load still carried, and cumulative cuts with load, spill and discharge. Flag discrepancies above 0.1% of excavated mass or 0.1 kg, whichever is larger.

Compare 256 and 512 Hz and 100 and 50 mm cells. Flag lost events, changes above 10% in total cut mass or positive work, and shifts above 20% in peak resistance. Report failures alongside results. Display the actual surface used for contact and verify it after a cut and reset. Measure throughput again with soil, including observation, reset and update costs. As a planning budget, allow one hour per million decisions at 32 decisions per simulated second on the local 8 GB GPU. Report shortfalls. This scripted test cannot establish skill acquisition, soil accuracy or a safe load.

## Contact and observation checks before learning

Start with the motion a viewer can see. Reconstruct the steel and ground independently from the recorded poses, mesh vertices and soil columns. For each pass, measure the tooth direction and velocity at entry, and the depth of the underside against the current surface. Repeat the old nearly vertical approach with the same power limits. A loaded underside must resist motion even when the cutting edge sweeps no cells. In the draw, aim the teeth into the cut and require forward motion along them. Flag entry misalignment above 35° or a centre wear strip more than 50 mm inside uncut ground. These are numerical screens for this model.

Check contact from below, behind and both sides, a clear tool, and a track meeting a steep face in both directions. Compare the trench crossing with identical commands on restored ground. Check slope relaxation against a stable incline and a steep pile. Count mass on the ground, in the bucket and in flight once each. Require time between release and landing, and test the force from accelerating a retained load separately from its weight.

Give the pressure controller identical measurement histories under different hidden forces. It must issue identical requests until an observable changes. Repeat the two-pass checks, timestep and grid comparisons, independent resets and throughput measurements above. Investigate discrepancies at individual events as well as over the whole run. Preserve failed controls. Physical calibration requires independent measurements.

## Reliability on a uniform bed

Keep the machine fixed. Compare parked, locked and coasting tracks under load and on a grade. Separate belt travel, rotation of the base and translation of the contact patch. A compliant track can deflect before sliding. Test release and reversal, check for persistent creep below the friction limit and require slip above it. Repeat the two passes with and without soil ahead.

On the reference sand compare 100, 50 and 25 mm cells and 256, 512 and 1,024 Hz. Vary one at a time, then check the fine pair. Include translated and rotated cuts, retracing and a deeper second pass. Flag changes above 10% in either nonzero scoop against the finer result, in addition to the total mass, work and resistance checks above. Investigate individual events and publish failures. Choose a working resolution on evidence from the two finer settings.

Test a submerged back and both cheeks pushing material, breakout, repeated loading and contact with a compacted patch. Account for the cost of raising a berm. Check mass, momentum and energy separately through pickup, carry, spill, flight and impact. Report missing terms. Compare uniform beds of loose and dense sand, gravel, cohesive soil and clay with the reference sand. Treat these as sensitivity tests until measured. Keep one material per run. Repeat CPU and CUDA comparisons, independent resets and the end-to-end simulation timing with the same sample network workload. No policy controls the machine in these checks.

## Physical limits of the two-pass task

Reconstruct the steel against the changing surface through entry, draw, curl and withdrawal. Keep the 50 mm underside screen. Report the nearest column and the interpolated wall depth separately on both cheeks, including the worst frame. Investigate any interpolated overlap beyond 50 mm. At a steep wall distinguish a corner touching a high neighbour from a buried face by measuring how much steel is below the surface. Check sustained pressure under a known soil cover at rest, work on withdrawal, and resistance during repeated and sideways pushes. Compare force, support and hydraulic work with independent limiting cases and published experiments under comparable conditions. Report missing inputs and discrepancies. Do not fit the assumed materials to the script.

Separate the mass crossing the cutting edge from the net loss in excavated cells. Count retained material and falling packets once. Measure successful delivery by net mass added to the receiving area beyond y = 2 m. Report other ground gains separately. Compaction changes height without removing material. A return pass can handle the same soil twice.

Try short interrupted pulls, repeated reversals, overloaded buckets, grazing impacts, bed edges and rapid valve changes. Reject creation of mass or useful work, including during a short event hidden by later losses. Where the model cannot represent a physical outcome, stop the run and state why. Publish the tested range of loads, movements, slopes, depths, cell widths and step rates separately from the simulator's rejection limits. Keep the uniform-bed comparisons above.

## Repeatable training trials

Give each site a split, seed and uniform material. Generate the same site in metres on every grid. Separate the random draws for terrain, movements and instruments so that a change in sensor noise leaves the job unchanged. Reserve validation and test draws for evaluation. Run the same command interface with a scripted driver or a learned one. Save the actual commands for a failed run so a changing controller cannot hide the failure.

For the first trench exercise, allow at most 5% of the requested volume each in missing soil and overdig. Require at least 95% of the requested mass in the receiving area, at most 1% disturbance elsewhere by volume, no local grade error over 50 mm and an empty bucket and sky. Limit missing depth to the larger of 2 mm and a quarter of the request so that tapered banks can meet the surface without requiring submillimetre cuts. Measure the actual trench grade. Correct for compaction when measuring material changes and off-site ruts. Report a false finish separately from running out of time. A scripted motion is a test input with no presumption of success.

Screen for a tilt over 20 degrees or both tracks unsupported for 0.1 s after settling. Reject invalid machine states, clearance and bed violations, and failed mass or hydraulic checks. These are conservative limits for these trials. They say nothing about safe operation in the field. Count rejected runs and preserve their inputs. Include at least 2,000 varied movements, compare matched cuts across cell widths and rates, and investigate changes above the two-pass limits. Measure the cost of collecting noisy delayed observations, resetting, scoring and updating a network. Report camera cost separately.

## Evidence

Set tolerances and intervention rules before evaluation. Score unseen sites for completion without assistance, false finishes, stops, collisions, time, energy and spillage. Measure untouched material and excess excavation separately so they cannot cancel. Preserve revisions, configurations, seeds, checkpoints, per-run measurements and replays.

The minimal 3D viewer plays three selected examples, one per task. Label each as selected and retain its seed, configuration, policy and recorded states for replay. Include playback controls, an onboard view and the estimated map. Leave out scene editing. Report aggregate scores separately.

The paper question stays open. One candidate study would test a learned digging skill. Vary machine parameters and soil independently. Compare what can be decoded from network activations with what the raw observations reveal. Change the available history or policy memory in matched trials and measure how the bucket commands and outcomes change.
