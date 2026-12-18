# V2 simulation environment

Open an empty ground plane or load one of three small scenes to check motion and contact. The excavator in the [V1 demo](../README.md) runs separately. The [V2 geometry specification](excavator-geometry.md) compares its parts with the ZX120 drawings.

## Run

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
python -m pytest -q tests/test_world_physics.py tests/test_world_viewer.py
```

With the GPU extra installed, set `HMA_TEST_CUDA=1` in the environment and repeat the command to run the same checks on CUDA and compare the trajectories. In PowerShell, use `$env:HMA_TEST_CUDA = "1"`.
