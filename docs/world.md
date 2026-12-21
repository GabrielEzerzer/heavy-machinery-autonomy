# V2 simulation environment

Watch the ZX120 [dig twice and drive along the cut](#dig-twice-and-drive-along-the-cut), inspect the machine or run the rigid ground checks. The [V1 demo](../README.md) runs separately.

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

## Dig twice and drive along the cut

Install the GPU extra above. The soil kernels use Warp even on the CPU. Press Space to start, Right to advance one frame, R to reset and Home to restore the camera. The 72 s script sends joint targets and belt speeds at 32 Hz. Both passes draw the teeth towards the tracks before curling the bucket. The right track then runs along the cut and climbs out at its far end.

```sh
python -m hma.world --scene dig
python -m hma.world --scene dig --device cpu
python -m hma.world --scene dig --material clay
python -m hma.world --scene dig --record ../dig.npz
python -m hma.world --scene dig --replay ../dig.npz
```

Record to a new path. Replay needs only the base install with compatible model and package versions. It restores the material, machine, changed columns and falling soil at 32 Hz. Recordings without a material use reference sand. Older 71 s recordings still play with their original motion and instantaneous deposits.

The viewer draws the contact heights at cell centres. The flat border is scenery. Track loads are vertical reactions. Tool force includes the carried weight and inertial reaction. Readings come from the final physics step of each frame. Released and spilled masses are cumulative. Some of that material can still be in flight.

### How the machine interacts with soil

- Each [bed](../src/hma/world/terrain.py) starts with 2 m of one material. The [tracks](../src/hma/world/footprint.py) press on columns under the shoes and around the curved ends. Entering a column costs work. Permanent shortening lowers the surface without removing mass. It stops at 10% of available depth, up to 200 mm. There is no rigid support plane.
- Each loaded track patch stores tangential stretch. The assumed shear stiffness is half the normal stiffness. Friction and cohesion bound the reaction. A parked machine can resist a sustained pull after a small deflection. A large enough pull still slides the tracks.
- The [850 mm lip](../src/hma/world/cutting.py) sweeps 16 sample heights per cell. Resistance includes passive earth pressure, cohesion, prior compaction work per unit volume and the work of raising soil into the bucket or spilling it over the sides. The blade can displace soil without capturing it.
- Samples on the [bucket steel](../src/hma/world/shell.py) carry pressure and resist sliding. The back and cheeks push soil aside. The model mobilizes half of the exposed swept volume and deposits it 300 mm ahead of the push. These are assumptions. Raising a berm costs work. During withdrawal the steel can recover stored elastic work. Overburden, cohesion and adhesion resist breakout. The overburden term acts only during upward motion, so it misses the static load on buried steel.
- A [compliant point mass](../src/hma/world/payload.py) models the acceleration of up to 0.45 m³ of soil. Gravity can empty the bucket via the lip or the open mouth. Cohesion and steel adhesion resist sliding along the lip. The model scales the resisting areas with the two-thirds power of the fill fraction and divides the force by carried mass. A buried outlet blocks gravity discharge. If rotation leaves less energy for the departing mass, the exit speed falls. The bucket reacts to the change in momentum at release, including the moment about the wrist. [Falling soil](../src/hma/world/flight.py) follows ballistic paths from three discharge and two spill positions. Impacts spread mass across nearby columns. If the spread would lift soil too high, the solver favours the lowest columns inside the footprint. A moving tool pays for any remaining rise on immediate side spill.
- [Steep slopes](../src/hma/world/avalanche.py) relax through eight neighbours at 32, 64 or 256 Hz on 100, 50 or 25 mm cells. The model blocks exchange through the submerged steel and effective blade. The relaxation rate assumes a 50 mm mobile layer. Cohesion increases the stable slope using an assumed half-metre slip depth.
- The [controller](../src/hma/world/hydraulic.py) estimates attachment load from measured port pressures, changes in joint speed and nominal dynamics with a 25 ms filter. Changing the hidden soil force alone leaves requests unchanged until measurements respond. Base acceleration can bias the estimate. The simulated measurements are ideal. Zero travel commands use belt speed and its integral to hold the brakes. The integral has a 70 ms time constant and a torque limit. Reversal above 30 mm/s clears the correction.
- The run stops if the bucket or track bounds leave the bed, base tilt exceeds 60° or a sampled belly point hits soil. A [clearance check](../src/hma/world/clearance.py) rejects potential implement interference with the base or house on both rigid and deformable ground. These conservative checks discard the run. They do not model impacts, rollover or every linkage.

### Parking and material transfer

On fresh reference sand at 256 Hz with 100 mm cells, apply 10 kN horizontally at the bucket tip for one second after settling. The table gives forward base motion during the pull. The locked case constrains the rollers for this comparison only.

| Track mode | Previous model | Current model |
| --- | ---: | ---: |
| Parked | 48.10 mm | 3.38 mm |
| Locked | 42.77 mm | 1.57 mm |
| Coasting | 347.62 mm | 346.30 mm |

The parked belts rolled 1.76 mm on average. The centres of the two lower track runs slipped 1.63 mm on average, including the effect of base rotation. The base recovered 3.35 mm during the next second. A sideways pull moved the parked base 1.55 mm. On a 5° downhill bed the parked base moved under 0.02 mm between 1 and 2 s, while the coasting machine rolled 1.02 m. A locked footprint still slides under an 80 kN pull.

The following checks isolate where work enters and leaves the soil.

- A 1 m retrace shifted sideways by 20 mm picked up 1.625 kg without resistance in an earlier calculation. At 25 mm spacing the lip now absorbs 4.89 J against 4.82 J needed to lift this strip. It estimates work over one cell of travel and can defer pickup by up to one cell. This smooths forces at discrete sample crossings. Motion within the 2 µm crossing tolerance accumulates from the last swept pose. A prescribed pose jump with no velocity uses displacement to calculate the reaction.
- A 720 kg load leaving a bucket at 90° used to gain 2.64 kJ on a bucket translating at 2 m/s along the outlet. Including recoil gives the same 1.63 kJ loss as a stationary discharge, to within 0.01 J. These checks cover specified motions. They do not establish conservation under every rotation or transient.
- A 1 kg packet dropped 10 mm into a V-shaped trough now adds 0.095 J of gravitational energy to the bed against 0.098 J available. The earlier spread added 0.468 J. When even the lowest columns inside the footprint require more energy than a packet carries, the solver records the deficit. A 2 kg packet released only 0.25 mm above flat ground leaves 0.039 J unfunded. Impacts transfer momentum into stationary columns. See the [limits on impact and static loading](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/168).

### Uniform materials

Select one [material](../src/hma/world/material.py) per run with `--material`. The table shows sensitivity to several assumptions changing together. The machine and commands stay fixed. All loads are measured at the start of each swing at 256 Hz on 25 mm cells.

| Material | Density (kg/m³) | Friction angle | Steel friction | Cohesion / adhesion (kPa) | First carry | Second carry | Total cut | Spill | Final residue |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sand` | 1,600 | 30° | 0.289 | 0 / 0 | 303.2 kg | 198.2 kg | 507.6 kg | 6.3 kg | 0.0 kg |
| `loose-sand` | 1,440 | 28° | 0.25 | 0 / 0 | 302.1 kg | 180.4 kg | 516.7 kg | 34.3 kg | 0.0 kg |
| `dense-sand` | 1,740 | 36° | 0.36 | 0 / 0 | 270.3 kg | 201.5 kg | 471.8 kg | 0.0 kg | 0.0 kg |
| `gravel` | 1,850 | 39° | 0.40 | 0 / 0 | 268.9 kg | 193.8 kg | 462.7 kg | 0.0 kg | 0.0 kg |
| `cohesive` | 1,700 | 26° | 0.30 | 2.5 / 0.5 | 324.8 kg | 212.6 kg | 536.2 kg | 0.0 kg | 1.1 kg |
| `clay` | 1,760 | 19° | 0.24 | 6 / 1.5 | 358.4 kg | 231.5 kg | 576.4 kg | 0.0 kg | 13.5 kg |

Values are rounded independently. The second carry includes any residue from the first dump. The model lets the lip retain a small sticky load. The same dump command clears the sand and leaves 13.5 kg of clay. An inverted mouth can still discharge it.

Loose and dense sand densities approximate the dry unit weights in [FHWA Table 5-9](https://www.fhwa.dot.gov/engineering/geotech/pubs/05037/05a.cfm) divided by gravity. [Aggregate shear tests](https://www.fhwa.dot.gov/publications/research/infrastructure/structures/bridge/13068/index.cfm) and [soil bin measurements](https://cigrjournal.org/index.php/Ejounral/article/download/601/595/0#page=4) illustrate the kinds of measurements needed to identify friction, cohesion and adhesion. The combinations here, including stiffness and yield pressure, are illustrative. No matched excavation measurements establish these loads. The model omits pore pressure, water flow and time-dependent clay behaviour.


### Choosing the grid and timestep

The default uses 25 mm cells and 256 physics steps per second. Repeat the reference script from Python with `Dig(dx=0.025, hz=256)` from [hma.world.dig](../src/hma/world/dig.py). Set `device="cpu"` for the CPU reference. The table shows CUDA on sand. Each load is the mass retained through that swing. The last column compares the second load with the finest run.

| Steps/s | Cell | First load | Second load | Total cut | Positive motor work | Peak resistance | Second load difference |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 100 mm | 288.8 kg | 132.7 kg | 425.5 kg | 189.5 kJ | 23.79 kN | -35.2% |
| 256 | 50 mm | 302.1 kg | 179.9 kg | 488.2 kg | 192.0 kJ | 23.84 kN | -12.2% |
| 256 | 25 mm | 303.2 kg | 198.2 kg | 507.6 kg | 193.1 kJ | 23.80 kN | -3.2% |
| 512 | 50 mm | 301.5 kg | 183.5 kg | 491.4 kg | 192.3 kJ | 23.78 kN | -10.4% |
| 512 | 25 mm | 302.6 kg | 203.3 kg | 512.5 kg | 193.5 kJ | 23.77 kN | -0.8% |
| 1024 | 50 mm | 300.9 kg | 185.3 kg | 492.5 kg | 192.6 kJ | 23.73 kN | -9.5% |
| 1024 | 25 mm | 302.5 kg | 204.8 kg | 514.1 kg | 193.7 kJ | 23.78 kN | Reference |

Peak resistance is the magnitude of the lip and shell force with the carried weight and payload inertia removed. Motor work sums positive joint torque times displacement over individual drives. Lowering and braking cannot cancel work in this column.

**Resolution limits.** At 256 Hz, changing from 100 to 50 mm changes total excavation by 12.8% and the second load by 26.2% relative to the finer grid. At 50 mm and 512 Hz the second load still misses the 25 mm, 1,024 Hz reference by 10.4%. At 25 mm and 256 Hz the two loads are within 0.3% and 3.3% of that reference. A repeat with three offsets of a fraction of a cell and four rotations from −15° to 45° gave 302.3–303.3 kg and 192.9–198.8 kg. These ranges describe numerical sensitivity on one path.

In separate rear and sideways pushes and straight draws, halving cell width changed two-pass displacement and work by at most 6.5% and 8.8%. The second pass alone was more sensitive. From 100 to 50 mm, a sideways push displaced 18.8% less soil and rear push work changed 11.0%. From 50 to 25 mm, changes stayed below 5.3% and 4.9%. The prescribed tests covered 256, 512 and 1,024 Hz.

**Entry and clearance.** At the default settings the teeth entered within 6.3° of their direction of travel. At the start of successive swings the deepest cut was 175 and 224 mm. The centre wear strip stayed within 34 mm of the nearest column surface. One outer cheek reached 154 mm below a column height and 91 mm below the interpolated surface. The steel bears against the soil, but the model still allows overlap at steep walls. See [wall contact and grid sensitivity](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/169).

**Controls.** Removing soil ahead of the bucket lowered the boom head pressure at the first swing from 8.61 to 7.07 MPa. Restoring the ground ahead of the tracks just before driving reduced peak absolute roll from 3.61° to 0.19°. Both tracks stayed loaded. The base moved 0.30 mm forward before commanded travel, then finished 7.70 m forward of its start. The earlier 100 mm model moved 202 mm before travel. At the same 100 mm spacing the revised model moved 0.2 mm.

**Accounting.** Across seven CUDA and four CPU runs on sand, the discrepancy between net ground mass change and material carried or in flight stayed below 0.00003 kg. Cumulative excavation equals carried, released and spilled material to within 0.000001 kg. No impact required unpaid work on that script. The default CPU and CUDA runs differed by less than 0.007 mm per base position component and 0.001° per attachment joint over 72 s. The second load differed by 0.012 kg.

Peak shaft demand stayed below 47.3 kW. The largest rolling 250 ms hydraulic energy discrepancy was 0.21% at 256 Hz and under 0.014% at 1,024 Hz. During travel, machine and estimated bed spring energy less motor work plus joint damping fell by 25.3–26.9 kJ. The largest positive 250 ms change sampled at 32 Hz was below 0.15 J. This check covers travel only. It does not measure real soil properties or establish safe working loads. See [soil limits](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/164) and [hydraulic assumptions](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/158).

### Time a batch on CUDA

The [batch](../src/hma/world/batch.py) keeps pressure control, pump allocation, chamber integration, soil and machine dynamics on the GPU. It sends commands and checks for solver errors once per block. The viewer reads one world back for display. To time a headless batch, run this from Python with the GPU extra installed.

```python
import numpy as np
from hma.world.articulation import articulated_model
from hma.world.batch import Batch
from hma.world.dig import schedule
from hma.world.terrain import Terrain
from hma.world.throughput import measure

n = 8
model = articulated_model(tracks=True, soil_dx=0.025)
soil = Terrain(model, n, 0.025, "cuda:0")
batch = Batch(model, n, terrain=soil)
steps = schedule()[0].repeat(8, axis=0)
print(measure(batch, np.repeat(steps[:, None], n, axis=1), repeats=3))
```

The 8 GB RTX 2060 Super ran the full 72 s sand script at 256 Hz on 25 mm cells. Each batch ran one warm-up and three timed schedules. Each world followed the same commands and finished at 7.695 m with 507.64 kg excavated.

| Worlds | Decisions/s across all worlds | Decisions/s per world | Minutes per million decisions | Sampled GPU use |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 47.3 | 47.3 | 352.1 | 1,224 MiB |
| 8 | 262.5 | 32.8 | 63.5 | 1,608 MiB |
| 64 | 628.8 | 9.8 | 26.5 | 4,744 MiB |

Only the 64-world batch met the one-hour budget. Parallel execution trades slower progress in each world for more decisions overall. Memory samples include other uses of the device and can miss allocation peaks.

The [timing code](../src/hma/world/throughput.py) includes masked resets, state observations, a small neural network forward pass each decision and one gradient update per complete schedule. Its outputs do not steer the machine. Rendering, camera processing, rewards and policy learning are excluded. This measures the cost of scripted simulation with a sample workload.

## Drive, raise and swing on shared hydraulic power

Press Space to start. The regular run drives and brakes before raising the attachment, swinging 90° and lowering it. `--combined` starts the raise, swing and travel together. Both carry a fixed 250 kg point mass inside the bucket. `--near-lift` runs the regular schedule with a deliberate 2,600 kg overload. Keep the two switches separate.

```sh
python -m hma.world --scene hydraulic --device cpu
python -m hma.world --scene hydraulic --combined
python -m hma.world --scene hydraulic --near-lift
python -m hma.world --scene hydraulic --combined --record combined.npz
python -m hma.world --scene hydraulic --replay combined.npz
```

Use a new recording path outside the checkout. The top right shows supply pressure, combined pump output, total shaft power and the left and right track loads. **Limited** means the pumps delivered less oil than requested on at least one branch. The limit can come from flow even below peak power. The track loads come from a CPU contact solve at the displayed pose. The initial frame has holding pressure but no elapsed pump interval.

### How the supply works

The [ZX120 specification, printed pages 4–5](https://machineryline.info/img/pdf/2/0/1734418340714314963/KA-EN200ID_ZX120.pdf#page=3) gives 65 kW net at 2,150 rpm, two main pumps of 105 L/min each, 34.3 MPa relief for travel and attachments and 32.3 MPa for swing. The following circuit is an approximation.

- Both pumps supply half the flow on one pressure line. Each active inlet signals its load. The highest charging pressure plus 0.6 MPa sets line pressure up to main relief. During a shortage, higher pressure leaves less flow available, which in turn reduces the required charging pressure. The allocator halves the interval between insufficient and sufficient pressure until it spans at most 100 Pa. It uses the sufficient end. With 3 kW for auxiliaries and 85% pump efficiency, 52.7 kW is available as pressure times flow. This gives just **92.2 L/min** at 34.3 MPa. Branches share shortages proportionally. An optional priority group takes its share first.
- The controller requests pressures. Each of six functions has two ports. A zero request vents that port to the tank. Positive requests meter oil with an assumed 12 ms response. Boom and arm can each request the full pair of pumps per inlet. Other inlets can request one pump each. The model assumes constant oil compliance, ideal makeup from the tank and unrestricted exhaust. There is no leakage, engine speed variation or energy recovery.
- Pressure acting on the two piston faces drives each cylinder. The changing pin distance converts that force to joint torque. The two boom cylinders act together. Swing and travel use constant displacements inferred from 34 kN m and 51 kN per side at relief. Each travel motor shares torque equally across five rollers. Zero speed commands braking. A free return on both ports permits coasting.
- The [circuit](../src/hma/world/hydraulic.py) admits oil during motion. It predicts the mean pressure from the current speed and metered flow, then updates storage using actual displacement. Both steps apply the same inlet limit. Excess flow returns to the tank if it would charge a port above supply pressure. Work here uses torque times actual angular displacement. The independent motor comparison below uses midpoint speeds. Controls and pressures run on the CPU for both backends. CUDA steps the rigid bodies.

### What the checks show

An [ideal bucket cylinder](../tests/test_world_chambers.py) at 60 L/min against 60 kN extended at 0.127 m/s and retracted at 0.250 m/s. Each 855 mm stroke delivered 51.3 kJ. In the assembled machine, a sustained curl command drove the bucket to 143.12° against the compliant 143° stop. Pressure reached 34.3 MPa while flow fell effectively to zero. These checks cover arithmetic and conservation. They cannot establish actual valve behaviour.

In the simultaneous test at 256 Hz, travel alone covered 1.08 m by 1.5 s. Adding the raise and swing left 0.54 m. Reducing the shaft limit to 40 kW left 0.36 m. Giving the boom priority increased its mean inlet flow from 60 to 67 L/min between 0.25 and 1.5 s and reduced travel to 0.52 m. After braking, all three cases reached the raised boom target with spare supply. In a separate skid turn, adding the same motions reduced base rotation speed at 1.5 s from 0.42 to 0.24 rad/s.

The [whole-machine checks](../tests/test_world_hydraulic.py) cover 15 s on CPU and CUDA at 256 and 512 Hz. At 256 Hz on the CPU, the ordinary run braked after 1.54 m, rolled another 0.248 m, swung 90° and lowered the tip by 0.992 m. Both tracks stayed down and the tool stayed clear. The overload lost right-track support by 10 mm at about 12.65 s and struck the pad at about 13.83 s. No attachment stalled at relief before lift. The power limit does not keep the machine upright.

The ordinary CPU run at 256 Hz used 98.9 kJ of shaft energy. On a 10° rigid grade the [parked belts](../tests/test_world_brake.py) rolled less than 0.04 mm each between 1 and 2 s. The base still slid 2.1 mm over that interval. Small positive flow requests can set the common pressure, so CPU and GPU differences can change pump losses. Treat short transients, skid turns, relief timing and the simulated load split as uncertain. There are no matching machine pressure and flow measurements here. The tests give no field performance or safe load rating.

### Reading a recording

Hydraulic recordings extend the rigid cycle archive below. The extra fields are `combined`, `power` in watts, the port `priority` mask and `oil`, one structured sample per frame. Ports run in swing, boom, arm, bucket, left and right order. The first face expands with cylinder extension or positive motor rotation. Pressures and valve commands are gauge Pa, flows are m³/s (subtract bypass from pump flow for inlet delivery), shaft and loss are W, stored energy, interval work and residual are J, and volume error is m³. Each command and flow belongs to the interval ending at the recorded state. Replay restores samples directly. To run the same pressure requests through physics again, pass each saved `command` after the initial frame to `Cycle.drive(None, None, None, valves=command)` on a fresh matching hydraulic cycle.

## Drive and swing with independent motors

Press Space to start. After a short settling period the machine accelerates to 0.8 m/s, brakes, raises the attachment, turns the upper body 90° and lowers it. The scene stops at 15 simulated seconds. Space runs it again. A point mass of 250 kg stays fixed inside the bucket. There is no visible soil. The targets follow a schedule. Feedback changes the torques needed to reach them.

```sh
python -m hma.world --scene cycle
python -m hma.world --scene cycle --device cpu
python -m hma.world --scene cycle --record cycle.npz
python -m hma.world --scene cycle --replay cycle.npz
python -m hma.world --scene cycle --near-lift --record overload.npz
python -m hma.world --scene cycle --replay overload.npz
```

Recording runs without a window. Supply a new filename outside the checkout. The archive stores the rate, payload, device, package versions, compiled model hash and one row per step including the initial state. Each row contains MuJoCo positions, velocities and the previous step's motor commands, in that order. Replay draws those states without advancing physics. It rejects a different compiled model, so use the same revision and compatible platform and packages. A new GPU run can differ slightly.

The [cycle tests](../tests/test_world_cycle.py) compare the first second, braking distance, final attitude, work, resting loads and replay at 256 and 512 Hz. At both rates on CPU and CUDA the base travelled about 1.57 m before braking and 0.226 m while stopping. The tip descended 0.992 m. The final left and right reactions were about 71 and 49 kN. Positive motor work was 29.6 kJ, summing positive torque times angular displacement per motor using midpoint speeds. This excludes losses in the power source.

### When a track lifts

`--near-lift` repeats the same commands with a deliberately excessive 2,600 kg point load. With the attachment raised at 90°, the empty machine's centre is 0.044 m left of centre and the load is 5.200 m left. The left roller line is at 0.995 m. Balancing moments gives 12,000 × (0.995 − 0.044) / (5.200 − 0.995) ≈ 2,714 kg. At 12 s the right track still carried 2.22 kN. Lowering increased the reach. The entire right track cleared the pad by 10 mm at 12.645–12.647 s on CPU and CUDA at both rates. The tool later struck the ground. This is a simulated failure with artificial supports and independent motors. It gives no safe load rating.

### What moves and what can collide

- The [arm controller](../src/hma/world/articulation.py) limits force using piston and annulus areas at 34.3 MPa. The derivative of pin distance with respect to joint angle converts force into torque, including the bucket linkage. Swing torque is limited to 34 kN m. These are independent limits. The rate targets, damping and actuator response are provisional. No shared pump, oil dynamics or engine budget is enforced across functions.
- The [mass model](#mass-and-balance) assigns cylinder and linkage inertia to neighbouring bodies at the Ready pose. The visible parts follow their pins. Their changing mass distribution, hose motion, joint compliance and pin loads remain unverified. The loaded machine has a free base and four powered joints.
- Boom, arm and bucket meshes can contact the plane. The tooth bevel can bear weight while the tip marker is still above ground. A separate [loaded contact test](../tests/test_world_articulation.py) exercises simultaneous tooth and roller contact on CUDA. An allocation of 64 constraint rows caused a false bounce. The driven scene reserves 400 rows and stops on a reported GPU overflow.
- The plane and rollers carry the moving base. The visible shoes stay fixed to the chassis. Pins, rails, cylinders, track frames, linkage and other visual parts do not produce collision forces. The [sampled clearance check](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/142#issuecomment-7872493505) excludes parts on the same body and cannot rule out interference between samples or in other motions.

### Travel and stability limits

The [travel approximation](../src/hma/world/drive.py) couples five hidden rollers per side. The [ZX120 specification](https://machineryline.info/img/pdf/2/0/1734418340714314963/KA-EN200ID_ZX120.pdf) gives 102 kN traction, 5.5 km/h travel and 65 kW engine power. Each side gets half the traction and 22.75 kW assuming 70% efficiency. Friction of 0.565 is assumed. The [travel tests](../tests/test_world_drive.py) use the locked mass in two poses. A zero command brakes, while `None` lets a side coast.

On level ground both poses stopped in about 0.13 m after coasting at 1 m/s. On a 10° slope the brake crept downhill at about 11 mm/s. With the arm extended sideways and opposite 1 m/s demands, the simulated machine slid about 1.66 m downhill in two seconds and turned at only 0.03 rad/s near the end. Step climbing depends on the artificial roller radius and spacing. These outcomes do not establish gradeability or obstacle clearance.

The separate [first-lift experiment](../src/hma/world/stability.py) locks the joints and varies retained mass. It tests the moment about the front idler line or the outside shoe edge. Lift requires a growing gap above 10 mm at the opposite supports, checked every quarter second for three seconds. Compare the last hold and first lift with the moment prediction.

```python
from hma.world.stability import Case, bracket, chart, sweep

print(bracket(Case("Reach", side=True)))
print(bracket(Case("Reach", side=False, ledge=1.395, divisions=1), device="cuda:0"))
print(max(abs(row.error) for row in sweep()))
print(max(abs(row.error) for row in sweep(clip=False)))
print(*chart(), sep="\n")
```

With fixed samples a ledge can lie between contacts. The worst bracket midpoint missed the intended edge prediction by 64%. Clipping the support grid to the known rectangle placed the last sample on the edge and reduced the worst discrepancy below 1.2% across 240 CPU cases. This correction applies only to the locked experiment with a known edge. It does not repair travel over arbitrary terrain.

The [lift chart](https://machineryline.info/img/pdf/2/0/1734418340714314963/KA-EN200ID_ZX120.pdf#page=4) is a separate check at the bucket pin without the bucket. Use 75% of the tipping moment divided by the load arm. The ten unstarred maximum-reach entries were transcribed in V1 and excluded from fitting here. Using lug tips for ground, the four front predictions are 1.3–2.9% low. The six side predictions are 8.1–12.4% low at the travelling roller centres and 16.7–18.8% high at the outer shoe edge. [ISO 10567 §4.1.4](https://cdn.standards.iteh.ai/samples/32386/fd71a5e30af04543a91dd12cf1f22459/ISO-10567-2007.pdf#page=9) uses the roller-to-link pivot. Its location on this machine is unverified. Neither calculation gives a safe working load.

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
