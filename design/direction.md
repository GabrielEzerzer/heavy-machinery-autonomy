# V2 · Autonomous earthmoving in simulation

Give an excavator a target surface, a work boundary and a destination for displaced material. It must finish the job on an unfamiliar site without an operator choosing its moves. A trench has to reach the specified depth along its length. A truck has to receive the requested material. Grading has to leave the specified surface.

These are design goals. [V1](../docs/results.md) measured propping and turning in simulation. Nothing here establishes performance or safety on a real excavator.

## Who decides what happens next?

The job specifies the result in a site coordinate frame. The first experiment can use surveyed markers visible to the camera to establish that frame. Give the controller a calibrated camera, joint and track encoders, hydraulic pressures and an inertial unit. Each observation carries a timestamp. Test stereo or lidar if one camera cannot resolve the geometry reliably.

Give the controller the job tolerances. Keep the simulator's true terrain, poses, soil properties, machine parameters, seed and verdict out of its inputs. An independent scorer can read them. Label any training or diagnostic run with privileged information and evaluate the final system without it.

1. **Survey.** Estimate pose, terrain height, obstacles and clearance around the arm and counterweight. Record how recently each patch was seen and how uncertain it is. An unseen patch still needs inspection.
2. **Choose.** Compare reachable cuts, dump sites and standing positions. Account for travel, clearance, stability and a route out. Choose when to look again, turn the upper structure or move the tracks.
3. **Act.** Ask a controller to execute one skill. Return progress, a measured outcome or a reason to interrupt. A separate monitor can stop motion when operating limits are exceeded.
4. **Check.** Invalidate the affected map after each cut or deposit. Reobserve, compare the surface with the job and decide again. Bound retries. Report a blocked job separately from a completed one.

This division lets a conventional controller, a learned policy and a learned correction to a controller face the same job. The [excavation planning study](https://doi.org/10.1109/TFR.2024.3485037) and [bucket filling study](https://doi.org/10.1109/TFR.2024.3432508) provide comparisons for the two levels.

## First test of autonomy

Use a trench longer than the arm can reach from one position. In paired trials, block opposite approaches, leave an unexpectedly shallow cut or obscure an unfinished patch. Keep the requested trench the same. The machine should choose a feasible approach, move to reach the rest, revisit a poor cut and seek a better view before declaring completion. Include a case with no feasible route.

Start with simplified scoop outcomes to isolate planning. Compare a fixed sequence, a planner given the true site for diagnosis and the same planner using sensors. If the second fails, investigate decisions. If only the third fails, measure pose, visibility and depth errors. Repeat with physical digging before making any claim about excavation.

## What the simulation must account for

- **Machine.** Check linkage geometry, cylinder work, pressure response, track slip and stability. Travel, swing and arm share one engine. Test simultaneous motion under load and refine the physics step until event outcomes are stable.
- **Soil.** A cut must resist the tool and change the terrain. Account for mass in the ground, bucket, spill and truck even when bulk density changes. Test sideways spill and a second pass over disturbed ground. Use [measured small-bin forces](https://ntrs.nasa.gov/citations/20200003063) to challenge a model on cuts withheld from fitting. Full-scale performance needs separate evidence.
- **Compute.** Compare a local GPU implementation with an independent reference using the same commands and initial conditions. Measure error, memory, complete training steps per second and time to a fixed skill level. Include sensors, resets, soil and learning updates. A faster approximation has to preserve the outcomes that decide the job.

## Evidence

Set tolerances and intervention rules before evaluation. Score unseen sites for completion without assistance, false finishes, stops, collisions, time, energy and spillage. Measure untouched material and excess excavation separately so they cannot cancel. Preserve revisions, configurations, seeds, checkpoints, per-run measurements and replays.

Show one labelled replay per task with playback controls, an onboard view and the estimated map. Report aggregate scores separately. For a separate study, vary the observations and policy memory on matched trials. Test whether what can be decoded from the network actually changes its decisions.
