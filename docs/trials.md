# Repeat an excavation trial

A driver can execute both passes and leave most of the trench unfinished. The job asks for a surface and a destination. Running out of commands says nothing about either one.

## Run the same site twice

Install the [world](world.md) with the CPU test dependencies or the GPU extra. Give the first command an unused path outside the checkout. The second command regenerates the bed and executes the stored targets, including any interrupted movements.

```sh
python -m pip install -e ".[dev]"
python -m hma.world.experiment ../trial.npz --seed 19 --split validation --challenge --dx 0.1
python -m hma.world.experiment ../trial.npz --replay
```

The example uses a coarse 100 mm grid for speed. Use the default 25 mm grid at 256 Hz for decisions about the reference dig. Check sensitivity to 512 or 1,024 Hz and 50 mm on unfamiliar jobs. Add `--device cuda:0` to use CUDA. With a GPU, `--count 6` runs six consecutive seeds together. Each batch uses one material, selected with `--material` from sand, loose-sand, dense-sand, gravel, cohesive and clay.

The archive preserves issued and accepted actions, claims, job, material parameters, model signature, device, package versions, revision and source digest. Replay checks the model and the regenerated site and executes the stored targets again. A faulting action is saved too.

Check `original_attempt` before interpreting a command rerun. Its status covers the batch. A scored batch reached the evaluator even if every job failed. A stopped batch ended without a score, and a failed batch hit an execution error. The archive keeps the reason when known. Call `close(reason=...)` for a caller stop and `save_inputs` before resetting. A successful rerun leaves the original attempt unchanged.

Read `trace_compared` before using the rerun as evidence.

- `true` means the recording and rerun used the same device name. Replay compares the instruments, positions, velocities, forces, terrain changes, packets and result. A mismatch sets `first_different_channel` and exits with an error. A match sets it to `null`.
- `false` means the archive contains commands alone or the device name changed. The results describe the new run. Different solvers and versions can diverge.

Schema 3 binds the trace flag, batch outcome and scoring rule to the inputs. A declared trace requires instruments, states and pickup columns for every lane. Older archives report `unknown` for the attempt and rule comparison. They cannot distinguish loss of all state channels from a command archive or loss of all pickup columns from an older trace without them.

Offline verification reports the original measurements under `monitor` and the current rescore under `result`. The experiment's `--replay` reports `results` from running the commands again. Both reports compare the recorded and current rule IDs, limits and units under `scoring`. Check `comparison` even if both verdicts agree. A discrepancy with a recorded result still fails verification.

To inspect what happened the first time, add `--record` when creating the archive or pass `record=True` to `reset`. A completed trial then includes the states, changed columns, gross pickup by column, airborne positions and velocities, instrument vectors and timestamps for each decision, and the average of the solver's velocities over its physics steps. Inspect one machine with `python -m hma.world.verify ../trial.npz --lane 0`. The [independent replay](verification.md) checks physical events and computes the result again without rerunning the contact solver. It checks `time_s` against the accepted action count divided by 32. A claim at reset has one initial frame, zero elapsed seconds and still counts as a false finish if work remains. Camera images are excluded. Recording every machine in a large batch costs memory and disk space, so use it selectively.

## Repeat the movement checks

Run `python -m hma.world.qualify ../movement-checks --profile campaign --device cuda:0` for six validation sites on each of six materials. The same seeds, geometry and commands apply across soils. Each run has 70 one-second challenges, giving 2,520 intervals in total. The intervals in a run share history. Use `--seed` to set the first of six consecutive seeds and choose a new output directory for each set.

In the [earlier six sand cases](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/pull/171) at 256 Hz, the second load differed from the 25 mm grid by up to 20.7% at 100 mm and 4.6% at 50 mm. The corresponding differences in total cut were 11.6% and 2.8%. Keep the coarse cases as diagnostics. See [the grid sensitivity study](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/169).

## Change one condition

```python
from dataclasses import replace
from hma.world.scenario import Scenario

base = Scenario(19, split="validation")
same_site_new_driver = replace(base, motion_seed=81)
same_motion_new_noise = replace(base, sensor_seed=12)
same_geometry_on_clay = replace(base, material="clay")
```

Each split uses its own random streams. Streams 0 and 1 choose the job and relief, 2 and 3 supply reference motion and disturbances, and 10, 11 and 12 drive instrument, colour and depth noise. A controller chooses its own actions. The environment applies no scripted variations to those actions. Keep test cases for final evaluation. The site seed selects the rotated trench, its dimensions, the starting relief and the default motion and noise streams. The relief is smooth within ±35 mm and fades to a level starting pad. The trench floor is 210 to 260 mm below the datum. Banks rise 0.4 m per horizontal metre to meet the bed. The receiving zone starts beyond y = 2 m. All geometry uses metres in the same 20 m square. Changing the grid resamples the same job.

`commands()` retargets the two draws, their approaches, curls and travel. `challenge=True` adds 70 independently sampled, one-second variations over the 72 s script. A squared sine returns each offset to zero at the next boundary. Peak deviations in swing, boom, arm and bucket are bounded by 0.012, 0.005, 0.006 and 0.020 radians. Each belt can vary by 0.06 m/s at cruise. The variation scales with the scheduled speed and vanishes at rest. These disturbances probe a neighbourhood of the script. Consecutive movements share the evolving machine and bed.

## Connect a controller

```python
from hma.world.trials import Trials

def evaluate(driver, job, archive):
    env = Trials(device="cpu", material=job.material)
    assignment = job.specification()
    try:
        observation, = env.reset([job])
        for _ in range(env.horizon):
            action, finished = driver(assignment, observation)
            if finished:
                break
            observation, = env.step([action])
        return env.finish(claimed=[finished])[0]
    finally:
        env.close()
        env.save_inputs(archive)
```

Give the driver only the assignment and sensor packet. The assignment describes the floor, bank slope, receiving zone and tolerances. The initial bed, target raster outside the floor, seed, soil, true pose, forced stops and scoring data belong to the evaluator. For paired tests, reset the driver history too.

A step takes one row per machine. Supply absolute targets in radians for swing within ±π, boom, arm and bucket within [joint travel](world.md#inspect-the-excavator), then left and right belt speeds up to ±5.5 km/h expressed in m/s. The hydraulic circuit follows the targets. Invalid commands raise before advancing. Each step lasts 1/32 s. The default horizon is 2,304 decisions. The sites of a `Trials` batch reset and finish together. Use [`Worlds`](#run-many-sites-at-once) when they stop at different times. A batch stop gives no individual stop reason. A dynamics exception invalidates the block. Discard its samples, retain the inputs and reset before continuing. For a suspect lane, use `read_inputs(path)` to recover the constructor settings, jobs, actions and claims. Set `count=1` and replay that lane separately to isolate it.

## Run many sites at once

Collect training data through `Worlds`. All sites share each physics step on one CUDA device, but every site has its own job, clock, score and archive, so one can finish or fail while its neighbours keep digging.

```python
from hma.world.worlds import Worlds

def collect(policy, jobs, decisions, count=32):
    env = Worlds(count, dx=0.1)
    try:
        packets = env.reset({world: next(jobs) for world in range(count)})
        for _ in range(decisions):
            packets, faults = env.step(policy(packets))
            done = [*faults, *(w for w in packets if env.tick[w] == env.horizon)]
            for world in set(done) - set(faults):
                env.finish(world)
            if done:
                packets |= env.reset({world: next(jobs) for world in done})
    finally:
        env.close()
```

`step` takes one row of targets per world and ignores the rows of idle ones. It returns the packets of the worlds still running, and a reason for each world whose attempt just failed a simulation check. A failed attempt has no score. Discard its samples. An error of the physics step itself ends every attempt and is raised.

`finish(world, claimed=...)` scores one attempt, `stop(*worlds, reason=...)` ends attempts without a score and `save_inputs(world, path)` writes the same archive as a single trial. Read `terrain.height` or `state()` for a reward before the next `step` or `reset` replaces them. To keep the device busy, split `step` into `send`, `receive` and `packets`, and let two `Worlds` take turns: while the device works on one, read the other and send its next decision. A single `Worlds` can also `send` between `receive` and `packets` when a decision does not depend on the last readings. Ask for soil with `send(actions, soil=("height",))` and find it in `soil` after `receive`. `Worlds` stores no per-step trace. Replay an archive in `Trials` with `record=True` to inspect that dig. `Trials` with one site is the reference that a world in a batch has to match.

Add `camera=True, depth=True, colour=False` for [depth](vision.md#what-the-camera-delivers) in every packet. Each world has its own exposure clock, delay, noise and mount error, seeded by its job. The worlds share one OpenGL context and start their depth images one after another, so drawing time grows with the number of worlds that expose in a decision. A map or driver that reads the images runs on the CPU for each world.

## What the controller sees

The instruments report joint and mean roller angles and rates, twelve port pressures in Pa, a body gyro and base-origin specific force in m/s². The accelerometer uses the last interval's velocity change with gravity removed, rotated into the body frame. Initial translational acceleration is assumed zero. `timestamp` gives the sample time in seconds. A one-tick delay repeats the initial sample at the first step. Per-run offsets, per-sample noise and quantisation in [sensors.py](../src/hma/world/sensors.py) are assumptions. `vector(packet)` supplies 30 scaled float32 values without time.

Use `camera=True` or `--camera` for one world with offscreen OpenGL, or pass `camera=True` to [`Worlds`](#run-many-sites-at-once). The 320 × 180 camera is fixed to the upper structure at (1.18, 0.78, 1.52) m, facing 15° right and 24° down with a 60° vertical field of view. A 16 Hz exposure arrives two control ticks later. The initial image fills the delay. RGB includes the moving machine, changing surface, carried load and airborne soil, without viewer annotations or surface colour coding. Each visible sphere represents a packet of soil. The projected area scales with packet mass and density. Eight moving samples cover the opening. The spheres indicate transported material and cannot resolve individual grains. `camera_time_s` is separate from the instrument timestamp. Add `depth=True` for [aligned depth](vision.md#what-the-camera-delivers). `ideal=True` removes sensor errors and delay and captures every tick.

## Interpret the result

The scorer reconstructs uncompacted volume from height and shortening. It measures missing and excess volumes independently. Rehandling soil can increase cumulative cut without increasing delivery. Compaction alone cannot earn removal. The grade check uses the actual surface in the trench and discounts compaction in ruts outside it. A tapered bank can have up to 2 mm of material left even where the requested depth is smaller. All remaining material still counts toward missing volume. Read `delivered_kg` as signed net gain inside the receiving area. `spilled_kg` counts all side releases, including any later recovered. The [job limits](../design/direction.md#repeatable-training-trials) are illustrative. A claim on an unfinished site sets `false_finish`. Exhausting the horizon without a claim or completion sets `timeout`. A successful command invocation means the experiment ran. Check `complete` separately.

The substep monitor integrates shaft input and the hydraulic energy residual, checks pressure and flow and records the largest absolute energy error as a fraction of that step's input, the worst tilt and longest loss of both track loads. At each physics step, the trial also reconstructs both soil mass balances and the energy exchanged with the hydraulic circuit. A mass discrepancy above the larger of 0.1 kg and 0.1% of the cut or an energy discrepancy above 2% of shaft input plus 1 microjoule invalidates the run even if a later step cancels it. One part of the energy error is known and is taken out first. The machine is pushed at the pressure expected from its speed at the start of the step, and the oil then settles at another pressure from the strokes that really happened. The difference between the two times the volume swept is the known part. It goes both ways and is large when the belts brake hard or the teeth strike. The largest error the monitor records still includes it, and so does the 2% limit on the whole run. On the card a step weighs the soil that each kernel reports it changed, and the whole bed is weighed after the last step of a launch. Soil that changes without a report and returns within one launch goes unseen.

The contact screen samples triangle interiors as well as vertices at each physics step and checks the end of the command block. It measures runner overlap against the nearest column and interpolated depth for runners, shell and cheeks. Unsupported contact between soil and the boom, arm or upper structure invalidates the run. An overlap above 50 mm sets `inspect_contact`, withholds completion and makes the CLI exit unsuccessfully. Examine both peak ticks. Discrete sampling cannot exclude contact between samples or establish energy conservation for every soil transfer.

Use `--learn` on the training split to measure collection and updates. A 64-unit tanh network uses measured signals and issued actions to predict the next six measured rates in scaled units. Each second it takes a gradient step on the CPU. The script still controls the machine. Timing includes reset, physics, transfers, instruments, optional camera, updates and final scoring. Model construction, command generation and archive I/O are excluded. This measures workload cost. It establishes no autonomous skill.
