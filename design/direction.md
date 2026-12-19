# V2 · Autonomous earthmoving in simulation

Give an excavator a target surface, a work boundary and a destination for displaced material. It must finish the job on an unfamiliar site without an operator choosing its moves. A trench has to reach the specified depth along its length. A truck has to receive the requested material. Grading has to leave the specified surface.

These are design goals. [V1](../docs/results.md) measured propping and turning in simulation. Nothing here establishes performance or safety on a real excavator.

Physical and mathematical correctness comes first, followed by autonomy, local computing performance, scientific understanding and presentation. Reconsider each V1 component from its physical assumptions and replace it where the evidence warrants. Suspended loads are outside the scope of V2.

## Who decides what happens next?

The job specifies the result in a site coordinate frame. The first experiment assumes surveyed markers visible to the camera. Test localisation without those markers separately. Start with a calibrated camera, joint and track encoders, hydraulic pressures and an inertial unit. Each observation carries a timestamp. Test stereo or lidar if one camera cannot resolve the geometry reliably.

Give the controller the job tolerances. Keep the simulator's true terrain, poses, soil properties, machine parameters, seed and verdict out of its inputs. An independent scorer can read them. Label any training or diagnostic run with privileged information and evaluate the final system without it.

The architecture is open. Before implementation, compare an end-to-end learned policy with a planner that delegates skills to separate controllers. The proposed planner works as follows.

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

## Evidence

Set tolerances and intervention rules before evaluation. Score unseen sites for completion without assistance, false finishes, stops, collisions, time, energy and spillage. Measure untouched material and excess excavation separately so they cannot cancel. Preserve revisions, configurations, seeds, checkpoints, per-run measurements and replays.

The minimal 3D viewer plays three selected examples, one per task. Label each as selected and retain its seed, configuration, policy and recorded states for replay. Include playback controls, an onboard view and the estimated map. Leave out scene editing. Report aggregate scores separately.

The paper question stays open. One candidate study would test a learned digging skill. Vary machine parameters and soil independently. Compare what can be decoded from network activations with what the raw observations reveal. Change the available history or policy memory in matched trials and measure how the bucket commands and outcomes change.
