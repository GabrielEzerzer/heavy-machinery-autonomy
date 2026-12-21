# Heavy Machinery Autonomy

Can one controller run an excavator it has never seen? I built a simulated 12-tonne hydraulic excavator where every run draws a different machine: slower or faster valves, worn pumps, slack in the joints, different weights, late and noisy sensors. It has to prop itself up on its bucket, and turn its tracks to a new heading while it's up there, on all of them without retuning.

The best propping controller combined calibration with a learned correction. The best turning controller used calibration alone. The [V1 study](docs/results.md) is complete. In the [V2 simulator](docs/world.md), a scripted hydraulic excavator digs twice and drives with one track along the cut.

<img src="docs/demo.gif" width="800" alt="Four copies of the same drawn excavator propping on its bucket, each run by a different controller, with a plot of commanded and measured tilt beside each: the baseline and the controller after 0.4M steps of training lift late and fail, the controller after 6.7M steps overshoots and fails, and the controller after calibration follows the command and passes">

One machine with slow valves, four controllers: the scripted baseline, two training checkpoints and the calibrated controller. Only the last one passes.

## Results

500 held-out machines (seeds 20,000,500 to 20,000,999), scored once after everything was tuned on development seeds.

| Task | Baseline | Trained | Calibrated | Calibrated, 95% interval |
|---|---|---|---|---|
| Prop | 6.0% | 87.2% | **97.0%** | 95.1 to 98.2% |
| Turn | 3.0% | 73.0% | **96.2%** | 94.1 to 97.6% |

A pass is the task's full rule, including setting the front down slower than 0.3 m/s. [docs/results.md](docs/results.md) has the failures by cause, the checkpoints and the charts.

## How it works

The excavator is a ZX120-class machine in [MuJoCo](https://mujoco.org) with a hydraulic model underneath: the controller opens valves, two pumps push oil into the cylinders, and a joint moves only once enough pressure builds. I trained PPO controllers as corrections on top of a scripted baseline. Their failures gathered on machines with long valve delays or late sensors, so the problem looked less like control and more like not knowing the machine. The calibrated controller runs 28 test moves on a level pad first and estimates the machine's delays, dead zones, valve sizes and sensor latency from its own readings. For propping a small trained correction still helps on top; for turning it runs alone.

[docs/overview.md](docs/overview.md) tells the whole story. The hydraulics, machine, propping and turning each have their own page in [docs/](docs/), and [docs/feature-map.md](docs/feature-map.md) lists what is built and what isn't.

## Try it

Python 3.12 or newer.

```
pip install -e ".[train]"
python -m hma.machine.demo
python -m hma.train train --out ../runs/prop --smoke
python -m hma.train score --out ../runs/prop/score --smoke
python -m hma.train play --checkpoint ../runs/prop/checkpoint
```

The demo opens a viewer and runs the arm through its range. `--smoke` runs in seconds; drop it for a full run, and add `--task turn` for turning. `pytest -q` runs the tests. [docs/running.md](docs/running.md) has the rest, including the typed-instruction step.

## Limits

- Simulation only. Nothing has been checked on a real excavator.
- Held-out machines come from the same ranges as training ones.
- Propping and turning were scored on level ground, with no load.

[docs/overview.md](docs/overview.md#limits) has the full list.

## Paper and licence

*Know the machine first: calibrating a simulated hydraulic excavator before learning to prop and turn on its bucket* (2026). [doi:10.5281/zenodo.25092020](https://doi.org/10.5281/zenodo.25092020)

The code is under the [PolyForm Noncommercial License 1.0.0](LICENSE.md): you may read, run and change it for noncommercial purposes. Third-party files keep their own licences and are credited where they are added. The machine model is converted from [pwri-opera/zx120_ros](https://github.com/pwri-opera/zx120_ros) under Apache-2.0; its [notice](src/hma/machine/assets/NOTICE) lists the changes.

Required Notice: Copyright 2026 Gabriel Ezerzer
