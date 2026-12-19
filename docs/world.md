# V2 simulation environment

Inspect the articulated excavator, open an empty ground plane or load one of three small scenes to check motion and contact. The [V1 demo](../README.md) runs separately.

## Inspect the excavator

Use Python 3.12 or newer in a virtual environment with desktop OpenGL.

```sh
python -m pip install -e .
python -m hma.world --scene excavator
```

Click the six poses or press 1 through 6. Click the minus and plus buttons to move one joint by one degree, or hold the keys below. The angles are in degrees. The readout shows the centre tooth's distance from the swing axis and its height above the ground in metres.

| Joint | Decrease / increase | Model travel |
| --- | --- | --- |
| Swing | A / Q | Continuous |
| Boom | S / W | −70° to 44° |
| Arm | D / E | 30° to 152° |
| Bucket | G / T | −33° to 143° |

Drag with the left button to orbit, right or middle to pan, and scroll to zoom. Home reframes the current pose. R restores the starting pose. F1 shows the keys and Esc closes the viewer.

The tracks stay fixed. A clearance warning means the requested pose was rejected and the last pose remains on screen. Below ground, a small reference platform replaces the grid so the tool stays visible. There is no material to dig. The [geometry checks and limits](excavator-geometry.md#v2-inspection-results) explain how the presets relate to the drawings.

Inspection uses native MuJoCo to position the parts directly. It never advances time. Joint masses and inertias are unit placeholders required by the compiler. Contact response, hydraulics, traction, balance and autonomous control are outside this model.

## Run a dynamics scene

Use Python 3.12 or newer in a virtual environment. From the repository root, install the GPU extra and open the viewer.

```sh
python -m pip install -e ".[gpu]"
python -m hma.world
```

The default device is the first NVIDIA CUDA GPU. The first run can take longer while Warp compiles kernels. The viewer needs a desktop with OpenGL support.

For the CPU reference, install the base package and select the device explicitly.

```sh
python -m pip install -e .
python -m hma.world --device cpu --scene drop
```

## Inspect motion

The viewer starts paused. Try a drop at quarter speed by pressing `-` twice and then Space. The clock shows simulated seconds. The selected speed is a target. If a frame takes longer than 100 ms, playback discards the excess time to keep the controls responsive.

| Action | Control |
| --- | --- |
| Orbit, pan, zoom | Left drag, right or middle drag, wheel |
| Restore the camera | Home |
| Play or pause | Space |
| Pause and advance one physics step | Right arrow |
| Reset the scene and pause | R |
| Change speed from 0.125× to 4× | `-` or `+` |
| Show or hide shortcuts | F1 |
| Close the window | Esc |

Select a scene at launch.

```sh
python -m hma.world --scene drop
python -m hma.world --scene slide
python -m hma.world --scene collision
```

Grid lines cross at whole metres, including the origin. The ground is at zero height with the positive Z axis pointing up. Gravity acts downward at 9.81 m/s². Both solvers advance 256 fixed steps per simulated second. The GPU path copies the state back after each batch so the native MuJoCo viewer can draw it.

## Check the physics

The drop checks free fall and support at rest. The slide checks the stopping distance of a block under friction. The collision checks the timing of contact and horizontal momentum transfer between two 1 kg spheres on a frictionless surface. These tests cover rigid bodies. They say nothing about soil deformation, excavation forces or machine performance.

Install the test dependencies and run the CPU checks without opening a window.

```sh
python -m pip install -e ".[dev]"
python -m pytest -q tests -k test_world
```

With the GPU extra installed, set `HMA_TEST_CUDA=1` in the environment and repeat the command to run the same checks on CUDA and compare the trajectories. In PowerShell, use `$env:HMA_TEST_CUDA = "1"`.
