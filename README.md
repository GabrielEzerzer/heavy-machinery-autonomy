# Heavy Machinery Autonomy

A simulated 12-tonne excavator that props itself up on its bucket, lifting the front of its tracks, and turns its tracks to a new heading while it's up there. Every run draws a different machine: slower or faster valves, a dead zone, worn pumps, slack in the joints, different weights, noisy and late sensors. The controllers have to work on all of them without retuning.

The project is finished.

<img src="docs/demo.gif" width="800" alt="Four copies of the same drawn excavator propping on its bucket, each run by a different controller, with a plot of commanded and measured tilt beside each: the baseline and the controller after 0.4M steps of training lift late and fail, the controller after 6.7M steps overshoots and fails, and the controller after calibration follows the command and passes">

Four controllers on one drawn machine (development seed 10,000,024), whose valves respond after 451 ms on average against the standard machine's 50 ms: the scripted baseline, a controller after 0.4M training steps, one after 6.7M steps, and the calibrated one. Only the calibrated one passes. I picked this machine because it shows each step; over 1024 development seeds the four pass 8.4%, 41.4%, 88.4% and 96.8%.

## What happened

The machine model is a hydraulic one, not a robot arm with torque motors. The controller opens valves; oil flows from two pumps into the cylinders; pressure builds; the joint moves when there is enough of it. That alone made things hard. A conventional path follower that kept the bucket tip within 1 cm of its line on an earlier, simpler model was off by 23 cm on average once the oil was in.

I trained PPO controllers on top of a scripted baseline, one per task. On 500 held-out machines they got propping to 87.2% and turning to 73.0%, where the baseline passes 6.0% and 3.0%. Better, but a long way from reliable.

The failures gathered on particular machines: for propping, those with long valve delays; for turning, those with long valve delays or high sensor latency, on both the development and the held-out seeds. That made me wonder whether the problem was control at all, or just not knowing the machine. To check, I gave a base controller the drawn machine's true parameters, something no real controller gets. On its own, with no learning, it passed 93.4% of propping and 97.3% of turning development seeds.

So the last piece is a calibration routine. Before the task, the machine runs 28 scripted test moves on a level pad, and an estimator works out its delays, dead zones, valve sizes, sensor latency, pressure offsets and track dead bands from its own sensor readings, nothing else. The base controller then runs on those estimates. For propping, a small trained correction on top still helps; for turning, both corrections I trained made it worse, so the calibrated base runs alone.

After calibration: **97.0%** propping and **96.2%** turning on 500 held-out machines.

Everything was chosen and tuned on development seeds, and the held-out seeds were scored once. An earlier held-out set got scored twice and its failures led to a change in the valve model, so it counts as used up; the [results doc](docs/results.md) has both sets.

## Results

Seeds 20,000,500 to 20,000,999, each drawing its own machine and task. A pass is the task's full pass rule, including setting the front down slower than 0.3 m/s. Calibration time is not counted.

| Task | Controller | Baseline pass | Controller pass | 95% interval |
|---|---|---|---|---|
| Prop | calibrated base with a trained correction | 6.0% (30) | 97.0% (485) | 95.1 to 98.2% |
| Turn | calibrated base alone | 3.0% (15) | 96.2% (481) | 94.1 to 97.6% |
| Prop | trained, without calibration | 6.0% (30) | 87.2% (436) | 84.0 to 89.8% |
| Turn | trained, without calibration | 3.0% (15) | 73.0% (365) | 68.9 to 76.7% |

Counts are of 500. The interval is the Wilson interval over the draw of seeds; it doesn't cover the spread between training runs. [Full results](docs/results.md): failures by cause, which checkpoints, how they were chosen, the charts.

## How it works

- **Hydraulics.** Four valve commands at 10 Hz pass through a delay, a lag, a dead zone and a valve curve into an open-centre valve fed by two pumps of up to 105 L/min. Chamber pressures come from oil compressibility, and pressure times piston area through each cylinder's lever arm is the joint torque. Nothing caps a joint's torque or speed directly; it stalls at the relief pressure and moves as fast as its oil allows. Return drops and orifices are sized to the technical manual's cycle times, so the strokes match by construction. [docs/hydraulics.md](docs/hydraulics.md)
- **The machine on the ground.** A ZX120-class excavator in [MuJoCo](https://mujoco.org), 12,000 kg, standing on two tracks of road wheels on rigid ground drawn from a seed, with collision shapes on every link except the cylinders and bucket linkage, and a slung concrete block it can lift. 75% of the model's tipping load is within −2.7% to +2.1% of every tipping-limited rating on the published lift chart. [docs/machine.md](docs/machine.md)
- **Propping.** Push the bucket into the ground ahead, lift the front of the tracks so the tilt follows a reference, hold, set down. A pass needs the tilt within ±3° for at least 80% of the hold and each front part of the tracks to land under 0.3 m/s. [docs/propping.md](docs/propping.md)
- **Turning.** Prop, counter-rotate the tracks so the undercarriage turns about the bucket, set down gently and swing the upper structure back over the tracks. The final heading has to land within 1.5° of the step. [docs/turning.md](docs/turning.md)
- **Training.** PPO from [Stable-Baselines3](https://stable-baselines3.readthedocs.io), several machines per scene. The policy adds a scaled, filtered correction to a base controller's commands rather than driving the valves itself. [docs/propping.md](docs/propping.md#propping-environment)
- **Calibration.** 28 test moves, 227.6 s of commands, then fits from the readings alone; the estimator imports only the circuit's fixed constants, so it can't peek at the machine. [docs/propping.md](docs/propping.md#propping-environment) (*Training option: calibrated base*)
- **Language step.** Type an instruction; a GPT model fills a small task specification (carry, prop, turn or travel); fixed checks refuse anything out of reach, over the rated lift capacity, or against published slope, edge and keep-out rules; a person confirms. Approved props and turns run in the viewer. [docs/language-step.md](docs/language-step.md)

What's built and what isn't: [docs/feature-map.md](docs/feature-map.md).

## Try it

Python 3.12 or newer. The install pins MuJoCo 4.0.1, the version the recorded physics snapshot and the held-out tables were measured on; MuJoCo 4.1.0 adds option fields the snapshot test does not know, and no result here has been checked on it ([issue 101](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/101)).

```
pip install -e .
python -m hma.machine.demo
python -m hma.task "put the pallet of kerbstones down at the near marker"
```

The first opens a viewer and runs the arm through its range. The second asks a GPT model for a task on the demo scene, checks it and asks you to confirm; it calls the [Codex CLI](https://github.com/openai/codex), which must be installed and signed in with your own ChatGPT account.

To train, score and watch, install the training extra and write output outside the repository:

```
pip install -e ".[train]"
python -m hma.train train --out ../runs/prop --smoke
python -m hma.train score --out ../runs/prop/score --smoke
python -m hma.train play --checkpoint ../runs/prop/checkpoint
```

`--smoke` runs for seconds; drop it for a full run. Add `--task turn` for turning. `pytest -q` runs the tests. [docs/running.md](docs/running.md) has the rest, including the commands that made the GIF.

## Limits

- Simulation only. Nothing here has been checked against a real excavator, and no real machine has been calibrated.
- Held-out machines are drawn from the same ranges as training machines. The results say nothing about a machine outside them.
- No controller carries a load, and the planner that would turn a carry or travel task into bucket paths was never built. Only props and turns run from a typed instruction.
- Propping and turning were scored on level ground. A separate controller props on rough ground (69.8% on the first held-out set); one controller for both was never trained.
- The tracks are simplified: discrete wheels, no track flex, no travel hydraulics, and turns run slower than a sliding-friction hand figure. [docs/feature-map.md](docs/feature-map.md#limits) lists these with their issues.
- An earlier version simulated soil and digging; it was removed and is in the repository's history.

## Licence

The code is under the [PolyForm Noncommercial License 1.0.0](LICENSE.md): you may read, run and change it for noncommercial purposes. Third-party files keep their own licences and are credited where they are added. The machine model is converted from [pwri-opera/zx120_ros](https://github.com/pwri-opera/zx120_ros) under Apache-2.0; its [notice](src/hma/machine/assets/NOTICE) lists the changes.

Required Notice: Copyright 2026 Gabriel Ezerzer
