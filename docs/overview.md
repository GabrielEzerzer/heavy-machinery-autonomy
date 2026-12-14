# Overview

The full account behind the README: what happened, step by step, and how each part works.

## What happened

The machine model is a hydraulic one, not a robot arm with torque motors. The controller opens valves; oil flows from two pumps into the cylinders; pressure builds; the joint moves when there is enough of it. That alone made things hard. A conventional path follower that kept the bucket tip within 1 cm of its line on an earlier, simpler model was off by 23 cm on average once the oil was in.

I trained PPO controllers on top of a scripted baseline, one per task. On 500 held-out machines they got propping to 87.2% and turning to 73.0%, where the baseline passes 6.0% and 3.0%. Better, but a long way from reliable.

The failures gathered on particular machines: for propping, those with long valve delays; for turning, those with long valve delays or high sensor latency, on both the development and the held-out seeds. That made me wonder whether the problem was control at all, or just not knowing the machine. To check, I gave a base controller the drawn machine's true parameters, something no real controller gets. On its own, with no learning, it passed 93.4% of propping and 97.3% of turning development seeds.

So the last piece is a calibration routine. Before the task, the machine runs 28 scripted test moves on a level pad, and an estimator works out its delays, dead zones, valve sizes, sensor latency, pressure offsets and track dead bands from its own sensor readings, nothing else. The base controller then runs on those estimates. For propping, a small trained correction on top still helps; for turning, both corrections I trained made it worse, so the calibrated base runs alone.

After calibration: **97.0%** propping and **96.2%** turning on 500 held-out machines.

Everything was chosen and tuned on development seeds, and the held-out seeds were scored once. An earlier held-out set got scored twice and its failures led to a change in the valve model, so it counts as used up; the [results doc](results.md) has both sets.

## How it works

- **Hydraulics.** Four valve commands at 10 Hz pass through a delay, a lag, a dead zone and a valve curve into an open-centre valve fed by two pumps of up to 105 L/min. Chamber pressures come from oil compressibility, and pressure times piston area through each cylinder's lever arm is the joint torque. Nothing caps a joint's torque or speed directly; it stalls at the relief pressure and moves as fast as its oil allows. Return drops and orifices are sized to the technical manual's cycle times, so the strokes match by construction. [docs/hydraulics.md](hydraulics.md)
- **The machine on the ground.** A ZX120-class excavator in [MuJoCo](https://mujoco.org), 12,000 kg, standing on two tracks of road wheels on rigid ground drawn from a seed, with collision shapes on every link except the cylinders and bucket linkage, and a slung concrete block it can lift. 75% of the model's tipping load is within −2.7% to +2.1% of every tipping-limited rating on the published lift chart. [docs/machine.md](machine.md)
- **Propping.** Push the bucket into the ground ahead, lift the front of the tracks so the tilt follows a reference, hold, set down. A pass needs the tilt within ±3° for at least 80% of the hold and each front part of the tracks to land under 0.3 m/s. [docs/propping.md](propping.md)
- **Turning.** Prop, counter-rotate the tracks so the undercarriage turns about the bucket, set down gently and swing the upper structure back over the tracks. The final heading has to land within 1.5° of the step. [docs/turning.md](turning.md)
- **Training.** PPO from [Stable-Baselines3](https://stable-baselines3.readthedocs.io), several machines per scene. The policy adds a scaled, filtered correction to a base controller's commands rather than driving the valves itself. [docs/propping.md](propping.md#propping-environment)
- **Calibration.** 28 test moves, 227.6 s of commands, then fits from the readings alone; the estimator imports only the circuit's fixed constants, so it can't peek at the machine. [docs/propping.md](propping.md#propping-environment) (*Calibrated base*)
- **Language step.** Type an instruction; a GPT model fills a small task specification (carry, prop, turn or travel); fixed checks refuse anything out of reach, over the rated lift capacity, or against published slope, edge and keep-out rules; a person confirms. Approved props and turns run in the viewer. [docs/language-step.md](language-step.md)

What's built and what isn't: [docs/feature-map.md](feature-map.md).

## Limits

- Simulation only. Nothing here has been checked against a real excavator, and no real machine has been calibrated.
- Held-out machines are drawn from the same ranges as training machines. The results say nothing about a machine outside them.
- No controller carries a load, and the planner that would turn a carry or travel task into bucket paths was never built. Only props and turns run from a typed instruction.
- Propping and turning were scored on level ground. A separate controller props on rough ground (69.8% on the first held-out set); one controller for both was never trained.
- The tracks are simplified: discrete wheels, no track flex, no travel hydraulics, and turns run slower than a sliding-friction hand figure. [docs/feature-map.md](feature-map.md#limits) lists these with their issues.
- An earlier version simulated soil and digging; it was removed and is in the repository's history.

