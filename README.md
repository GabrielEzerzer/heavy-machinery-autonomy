# Heavy Machinery Autonomy

An excavator should be able to take a target surface, dig it, put the soil where it belongs and notice what it missed. This project builds the simulation needed to learn and test that: a 12-tonne hydraulic excavator with tracks, shared pump power and ground that changes when the bucket or a track touches it.

Today a scripted machine digs twice and drives with one track along its cut. Every trial can be recorded, scored and checked again from its stored states. No learned digging policy has been demonstrated yet.

## Try it

Python 3.12 or newer, in a virtual environment. The viewer needs a desktop with OpenGL, and the dig scene runs on an NVIDIA GPU by default.

```sh
python -m pip install -e ".[gpu]"
python -m hma.world --scene excavator
python -m hma.world --scene dig
```

To run a trial on the CPU, replay it from its commands and run the tests:

```sh
python -m pip install -e ".[dev]"
python -m hma.world.experiment ../trial.npz --seed 19 --split validation --challenge --dx 0.1
python -m hma.world.experiment ../trial.npz --replay
python -m pytest -q
```

## Where it is going

- **One monitored simulator.** Training, evaluation and replay share the same physics, with checks on mass, energy and contact.
- **Onboard information only.** The controller gets delayed instruments and camera depth, and a map built from what it has already seen.
- **A learned local skill.** One policy digs, carries and deposits within an assigned patch.
- **Separate planning.** A planner moves the machine between patches, and a site coordinator divides the work between machines.

The [design](design/direction.md) sets out the tests each part must pass.

## Read more

- [The simulator](docs/world.md) and [the machine](docs/machine.md): physics, sources and assumptions
- [Trials](docs/trials.md) and [verification](docs/verification.md): scoring, recording and independent replay
- [Vision](docs/vision.md): what the cab camera sees and the map remembers
- [Source guide](src/hma/README.md): code and tests, step by step

## Limits

Simulation only. Soil properties and many machine details are assumed, and nothing has been checked on a real excavator.

## Earlier study, paper and licence

The first version studied propping and turning an excavator on its bucket. Its code, results and instructions are in [v1.0.0](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/tree/v1.0.0). The paper is *Know the machine first: calibrating a simulated hydraulic excavator before learning to prop and turn on its bucket* (2026), [doi:10.5281/zenodo.25092020](https://doi.org/10.5281/zenodo.25092020).

The code is under the [PolyForm Noncommercial License 1.0.0](LICENSE.md): you may read, run and change it for noncommercial purposes. Third-party files keep their own licences and are credited where they are added. The machine model is converted from [pwri-opera/zx120_ros](https://github.com/pwri-opera/zx120_ros) under Apache-2.0; its [notice](src/hma/machine/assets/NOTICE) lists the changes.

Required Notice: Copyright 2026 Gabriel Ezerzer
