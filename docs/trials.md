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

The archive contains the job inputs, grid and timing, sensor settings, actual 32 Hz actions and any finish claims. It records the producing device and model signature. Replay checks the model and a digest of the regenerated site, material properties and job. It can replay a faulting step. Keep the revision and dependencies with the results. Different solvers and versions can diverge. For a state recording of the standard two-pass dig, follow [physical verification](verification.md).

## Repeat the movement checks

The following Python example prints one JSON report per batch and saves the command inputs outside the checkout. Use a fresh directory. It exercises 36 sites and 2,520 perturbed intervals. The material groups have different sites, so their results do not isolate the effect of soil type.

```python
import subprocess
import sys
from pathlib import Path

from hma.world.material import SOILS

out = Path("../movement-checks")
out.mkdir()
for i, material in enumerate(SOILS):
    subprocess.run([
        sys.executable, "-m", "hma.world.experiment", str(out / f"{material}.npz"),
        "--device", "cuda:0", "--seed", str(6 * i), "--count", "6",
        "--material", material, "--split", "validation", "--challenge", "--dx", "0.05",
    ], check=True)
```

In the six sand cases at 256 Hz, the second load differed from the 25 mm grid by up to 20.7% at 100 mm and 4.6% at 50 mm. The corresponding differences in total cut were 11.6% and 2.8%. Keep the coarse cases as diagnostics. See [the grid sensitivity study](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/169).

## Change one condition

```python
from dataclasses import replace
from hma.world.scenario import Scenario

base = Scenario(19, split="validation")
same_site_new_driver = replace(base, motion_seed=81)
same_motion_new_noise = replace(base, sensor_seed=12)
same_geometry_on_clay = replace(base, material="clay")
```

Each split uses its own random streams. Keep test cases for final evaluation. The site seed selects the rotated trench, its dimensions, the starting relief and the default motion and noise streams. The relief is smooth within ±35 mm and fades to a level starting pad. The trench floor is 210 to 260 mm below the datum. Banks rise 0.4 m per horizontal metre to meet the bed. The receiving zone starts beyond y = 2 m. All geometry uses metres in the same 20 m square. Changing the grid resamples the same job.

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

A step takes one row per machine. Supply absolute targets in radians for swing within ±π, boom, arm and bucket within [joint travel](world.md#inspect-the-excavator), then left and right belt speeds up to ±5.5 km/h expressed in m/s. The hydraulic circuit follows the targets. Invalid commands raise before advancing. Each step lasts 1/32 s. The default horizon is 2,304 decisions. Batches reset and finish together. A dynamics exception invalidates the block. Discard its samples, retain the inputs and reset before continuing. For a suspect lane, use `read_inputs(path)` to recover the constructor settings, jobs, actions and claims. Set `count=1` and replay that lane separately to isolate it.

## What the controller sees

The instruments report joint and mean roller angles and rates, twelve port pressures in Pa, a body gyro and base-origin specific force in m/s². The accelerometer uses the last interval's velocity change with gravity removed, rotated into the body frame. Initial translational acceleration is assumed zero. `timestamp` gives the sample time in seconds. A one-tick delay repeats the initial sample at the first step. Per-run offsets, per-sample noise and quantisation in [sensors.py](../src/hma/world/sensors.py) are assumptions. `vector(packet)` supplies 30 scaled float32 values without time.

Use `camera=True` or `--camera` for one world with offscreen OpenGL. The 320 × 180 camera is fixed to the upper structure at (1.18, 0.78, 1.52) m, facing 15° right and 24° down with a 60° vertical field of view. A 16 Hz exposure arrives two control ticks later. The initial image fills the delay. RGB includes the moving machine, changing surface, carried load and airborne soil, without viewer annotations or surface colour coding. Each visible sphere represents a packet of soil. The [three discharge lanes](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/172) can look like continuous strands and limit what a controller can infer about the spread of a pour. `camera_time_s` is separate from the instrument timestamp. `ideal=True` removes sensor errors and delay and captures every tick.

## Interpret the result

The scorer reconstructs uncompacted volume from height and shortening. It measures missing and excess volumes independently. Rehandling soil can increase cumulative cut without increasing delivery. Compaction alone cannot earn removal. The grade check uses the actual surface in the trench and discounts compaction in ruts outside it. A tapered bank can have up to 2 mm of material left even where the requested depth is smaller. All remaining material still counts toward missing volume. Read `delivered_kg` as signed net gain inside the receiving area. `spilled_kg` counts all side releases, including any later recovered. The [job limits](../design/direction.md#repeatable-training-trials) are illustrative. A claim on an unfinished site sets `false_finish`. Exhausting the horizon without a claim or completion sets `timeout`. A successful command invocation means the experiment ran. Check `complete` separately.

The substep monitor integrates shaft input and the hydraulic energy residual, checks pressure and flow and records the largest absolute energy error as a fraction of that step's input, the worst tilt and longest loss of both track loads. At each physics step, the trial also reconstructs both soil mass balances and the energy exchanged with the hydraulic circuit. A mass discrepancy above the larger of 0.1 kg and 0.1% of the cut or an energy discrepancy above 2% of shaft input plus 1 microjoule invalidates the run even if a later step cancels it.

The contact screen samples runner overlap against the nearest column and interpolated depth for runners, shell and cheeks at 32 Hz. An overlap above 50 mm sets `inspect_contact`, withholds completion and makes the CLI exit unsuccessfully. Examine both peak ticks. This cannot exclude between-frame penetration or establish energy conservation for every soil transfer.

Use `--learn` on the training split to measure collection and updates. A 64-unit tanh network uses measured signals and issued actions to predict the next six measured rates in scaled units. Each second it takes a gradient step on the CPU. The script still controls the machine. Timing includes reset, physics, transfers, instruments, optional camera, updates and final scoring. Model construction, command generation and archive I/O are excluded. This measures workload cost. It establishes no autonomous skill.
