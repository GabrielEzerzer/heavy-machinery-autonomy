# V2 simulation environment

Inspect the articulated excavator, check its weight on the tracks, open an empty ground plane or run a small contact experiment. The [V1 demo](../README.md) runs separately.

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

## Check track support

Run the same release on the GPU or the CPU.

```sh
python -m hma.world --scene support
python -m hma.world --scene support --side-reach
python -m hma.world --scene support --device cpu
```

The empty machine starts 20 mm above a level pad. Its joints are locked in the Ready pose by default. Use `--side-reach` to repeat the experiment at full reach over the left track. The whole assembly can translate and rotate freely. Press Right to advance a single step or press `-` three times and Space to watch at one eighth speed. R repeats the release.

Watch the base height and the upward force on each track. Both forces start at zero. At rest their sum should approach 117.72 kN, the weight of 12,000 kg at 9.81 m/s². The split depends on where the mass sits. On either backend the viewer calculates these forces in native MuJoCo from the displayed state. A displayed force can differ from the force used to advance the previous step, especially at impact.

The [ground reference](excavator-geometry.md#ground-reference) is the bottom of the track lugs. Only two 2.88 m by 0.50 m flat soles contact the pad. A small negative base height represents contact compression in the model. The level-pad approximation cannot establish individual shoe pressures, tipping at an edge, traction or digging performance.

The [release tests](../tests/test_world_support.py) check free fall, contact timing, force and moment balance, drift and reset at 256 and 512 steps per second. The GPU check also reads the solver's contact forces directly at rest. The two step sizes give similar resting loads, but the maximum penetration during impact changes from about 1.2 to 2.6 mm. Contact begins at different points in the numerical step. Do not infer real impact forces from this experiment.

### Mass and balance

The [ZX120 specification, printed page 5](https://machineryline.info/img/pdf/2/0/1734418340714314963/KA-EN200ID_ZX120.pdf#page=3) gives the operating mass with 500 mm shoes. The [mass calculation](../src/hma/world/balance.py) uses the posed V2 geometry. The mass of a cylinder counts once even when its barrel and rod move with different parts.

| Assembly | kg | Basis |
| --- | ---: | --- |
| Lower frame and tracks | 3,629 | Estimated split of the basic machine |
| Upper structure, fuel and operator | 5,911 | Includes the 2,450 kg counterweight |
| Twin boom cylinders | 240 | Estimated from a similar machine |
| Boom including arm cylinder | 1,220 | Published total, 160 kg assigned to the cylinder |
| Arm including bucket cylinder and linkage | 600 | Published total, 100 kg assigned to the cylinder and 65 kg to the links |
| Empty bucket | 400 | Published |

The [machine mass sources](machine.md#machine-on-the-ground) explain the proxy split and fluid estimates. The 9,500 kg basic machine leaves 280 kg after fitting the front equipment to reach 12,000 kg. This model allocates that allowance to fuel and an operator. Adding separate oil and coolant estimates would exceed the stated operating mass by 147 kg. The allocation and internal equipment locations remain uncertain.

The model distributes mass over thin surfaces for the boom and arm, through the volume of the bucket plates and counterweight, and over simple shapes for internal equipment. It rotates each part's inertia into the base frame and combines them about the common centre of mass. No measured centre of mass or inertia was available.

Two [sensitivity checks](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/151) illustrate the uncertainty in Ready. Treating the counterweight as a thin shell shifts the balance point about 15 mm rearward. Moving the pumps, tanks and batteries 200 mm toward the centre shifts it 10 mm left and transfers about 0.56 kN from the right track to the left. Neither experiment bounds the actual error.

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
