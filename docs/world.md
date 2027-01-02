# V2 simulation environment

Follow a missed cut through the [engineering diagrams](../design/direction.md#trace-a-missed-trench) or go straight to the [source and tests](../src/hma/README.md).

Watch the ZX120 [dig twice and drive along the cut](#dig-twice-and-drive-along-the-cut), inspect the machine or run the rigid ground checks.

Use [repeatable excavation trials](trials.md) to vary the site or commands, supply delayed observations to a controller, or score a trench against the requested surface.

**Reading a pour.** While the bucket empties, every physics step releases soil from eight points across the 850 mm opening. They form four mirrored pairs that shift at each release, so the soil is spread evenly over the width instead of falling in fixed lines. Each point then follows its own ballistic path. The viewer draws it as a sphere whose outline covers the area its soil would fill in a sheet 60 mm thick. A higher physics rate gives more, smaller spheres with the same total area, and neighbours overlap. The even spread and the sheet thickness are assumptions. The picture cannot establish grain size, the width of a real falling stream or the fraction that would miss a narrow container. See [why the pour is spread this way](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/172).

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

Record to a new path. Replay needs only the base install with compatible model and package versions. It restores the material, machine, changed columns and falling soil at 32 Hz. On 100 and 50 mm cells it also restores the 16 contact cells within every changed column, so the replay checks measure steel and landing soil against the ground they met. Older recordings hold only the column heights. Recordings without a material use reference sand. Older 71 s recordings still play with their original motion and instantaneous deposits.

The viewer draws the contact heights at cell centres. The flat border is scenery. Track loads are vertical reactions. Tool force includes the carried weight and inertial reaction. Readings come from the final physics step of each frame. Released and spilled masses are cumulative. Some of that material can still be in flight.

### How the machine interacts with soil

- Each [bed](../src/hma/world/terrain.py) starts with 2 m of one material. The [tracks](../src/hma/world/footprint.py) press on columns under the shoes and around the curved ends. Entering a column costs work. Permanent shortening lowers the surface without removing mass. It stops at 10% of available depth, up to 200 mm. There is no rigid support plane.
- Each loaded track patch stores tangential stretch. The assumed shear stiffness is half the normal stiffness. Friction and cohesion bound the reaction. A parked machine can resist a sustained pull after a small deflection. A large enough pull still slides the tracks.
- The [850 mm lip](../src/hma/world/cutting.py) sweeps 16 sample heights per cell, which stay in the bed as a four by four grid. Steel, slides beside the bucket and landing soil use the same heights on 100 and 50 mm cells, so these meet and move soil in contact cells of 25 and 12.5 mm. A 25 mm cell acts as a whole. Resistance includes passive earth pressure, cohesion, prior compaction work per unit volume and the work of raising soil into the bucket or spilling it over the sides. The blade can displace soil without capturing it.
- Flat panels on the [bucket steel](../src/hma/world/shell.py), half a contact cell wide, carry pressure and resist sliding. Each stands for the steel samples it replaces and keeps their area, centre and spread. That gives the submerged share, mean depth and drag of a tilted panel without visiting its samples. Parallel plates stay in separate panels. The back and cheeks push soil aside. The ordinary push moves half the exposed swept volume 300 mm forward. Once outer steel overlaps the surface by more than 25 mm, a horizontal push can also move soil to the nearer side. Pressure and transport use the same square footprint, 50 mm wide. They read the soil where the steel stands at that step. Cap drag by the local pressure in each contact cell before averaging by covered area. Otherwise a deeply buried corner can raise the force on a shallow neighbour. Sideways relief scales with travel and exposure. Nine steel points on each panel, its corners, edge middles and centre, decide where soil yields, because one depth for the whole panel moves too much soil at a sloping edge. Each patch can only request enough to bring its mean overlap down to the 25 mm yield depth. The samples behind the panels are at most half a contact cell and at most one third of the yield depth apart. The deposit distance is 300 mm plus half the distance to the side edge. These are assumptions. The two rules use the larger transfer, and raising a berm costs work once. Stored elastic work and the material yield limit bound rebound. Cover above upward-facing steel bears on it at rest and during withdrawal. Cohesion and adhesion add resistance on withdrawal.
- A [compliant point mass](../src/hma/world/payload.py) models the acceleration of up to 0.45 m³ of soil. Gravity can empty the bucket via the lip or the open mouth. Cohesion and steel adhesion resist sliding along the lip. The model scales the resisting areas with the two-thirds power of the fill fraction and divides the force by carried mass. A buried outlet blocks gravity discharge. If rotation leaves less energy for the departing mass, the exit speed falls. The bucket reacts to the change in momentum at release, including the moment about the wrist. [Falling soil](../src/hma/world/flight.py) follows ballistic paths from eight moving discharge samples and two side spill positions. Four mirrored pairs sample the width of the opening. Their weights preserve the centre and second moment of a uniform distribution on every step. The phase advances on release. This assumes a uniform opening flux, and a short pour can still have visible sampling error. Both cameras draw the same packets with projected area equal to packet volume divided by an assumed 60 mm sheet thickness. Impacts spread mass across nearby contact cells. If the spread would lift soil too high, the solver favours the lowest contact cells inside the footprint. A moving tool pays for any remaining rise of side spill that lands as it is released or, within limits, just after.
- [Steep slopes](../src/hma/world/avalanche.py) relax through eight neighbours at 32, 64 or 256 Hz on 100, 50 or 25 mm cells. The model blocks exchange through the submerged steel and effective blade. On 100 and 50 mm cells, soil slides between contact cells instead, at the same rate, so a heap or a cut edge narrower than a column cannot stay steeper than repose. The step between two level columns stays until the columns themselves stand above repose. Around a bucket that reaches below the highest soil near it, the contact cells relax on every step and the steel holds them back. The relaxation rate assumes a 50 mm mobile layer. Cohesion increases the stable slope using an assumed half-metre slip depth.
- The [controller](../src/hma/world/hydraulic.py) estimates attachment load from measured port pressures, changes in joint speed and nominal dynamics with a 25 ms filter. Changing the hidden soil force alone leaves requests unchanged until measurements respond. Base acceleration can bias the estimate. The simulated measurements are ideal. Zero travel commands use belt speed and its integral to hold the brakes. The integral has a 70 ms time constant and a torque limit. Reversal above 30 mm/s clears the correction.
- The run stops if the bucket or track bounds leave the bed, base tilt exceeds 60° or soil intersects a sampled point on the boom, arm or upper guard. Under the chassis, soil is compared with a flat plate 1.5 m long, as wide as the gap between the shoes and 0.42 m above their base. Two checks apply: nine fixed points on the plate read whichever column they fall in, and every column whose centre is under the plate is compared at that centre. The plate is simpler than the chassis. It also stops the run for soil under an opening in the frame, where there is no metal to hit. It misses soil that reaches only the metal hanging up to 70 mm below it beside the tracks. It also misses soil of any height under the frame legs where they reach about 0.17 m past each end of the plate. A [clearance check](../src/hma/world/clearance.py) rejects potential implement interference with the base or house on both rigid and deformable ground. These conservative checks discard the run. They do not model impacts, rollover or every linkage.

### When a cut spills instead of filling the bucket

The [cutting model](../src/hma/world/cutting.py) compares the slopes from the load centre to the lip and through the open mouth. It tests the steeper downhill route. For dry sand, the model predicts sliding if that route slopes down from horizontal by more than the soil’s friction angle. Only the lip route includes extra resistance from cohesion and adhesion to steel. This resistance depends on the load.

If the predicted sliding acceleration is positive, the entire new cut spills at the sides. Otherwise, soil swept into the bucket can fill the space available at the start of the step. Only then does the model check how rotation and outlet burial affect discharge. A buried outlet can therefore keep the old load in the bucket while the whole new cut spills.

Whether a real bucket can loosen soil this way and stay empty, or keep a partial load without taking in more, remains uncertain. [Plow experiments](https://arxiv.org/pdf/1107.5494#page=2) measured a mound ahead of a blade with fins that prevented side loss. [Bucket tests in lunar soil simulant](https://ntrs.nasa.gov/citations/20210024616) measured mass over whole digging arcs. Neither gives the fraction retained during a steep cut, so the model keeps the slide test as an assumption.

To test it, drag empty and partly loaded buckets at fixed angles on both sides of the predicted threshold, with the outlet clear and buried. Distinguish the original load from newly cut soil. Weigh the new soil retained, the mound ahead and the side spill separately.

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
- A 1 kg packet dropped 10 mm into a V-shaped trough now adds 0.095 J of gravitational energy to the bed against 0.098 J available. The earlier spread added 0.468 J. Packet height denotes its mass centre. An isolated 2 kg packet centred just 0.25 mm above flat ground lacks 0.039 J to form a deposit of finite thickness. The simulation rejects that impact before depositing it. A layer whose centre includes half its thickness has more available energy. For an immediate buried side spill the moving tool supplies the shortfall. It also does so for spill launched on earlier steps. Clumps released a few millimetres apart land on top of one another, so the last can lack a few millijoules although each had enough when it left. The bucket pays for these later landings only while the clump is within 15 mm of the outlet it left and moves within 90 degrees of the lip's direction. In each step it pays at most 2% of the kinetic energy of its own mass at the speed of its lip, for both sides together. Spill that lands as it is released does not count toward that cap. The reach and the 2% are assumptions. These tests of distance, direction and speed stand in for contact and do not prove that the cheek presses on the clump. A slow lip can pay for little, so some slow drags still stop. Poured soil and spill the bucket has left behind also stop the run. No later landing can charge a distant bucket. Impacts transfer momentum into stationary columns.
- Repeating short pulls with pauses and reversals used to leave a 50 mm path untouched. The lip now retains progress across small disturbances and picks up 6.8 kg on a 100 mm deep, 850 mm wide draw in sand. Repeating a 0.5 mm pull, 0.1 mm reversal and 2 mm pull 40 times gives the same 12.96 kg as a steady draw over that distance. A final sample can still wait for more travel. A vibration that never crosses a sample can meet resistance without removing soil.

### What the two passes moved

The following figures describe the [previously recorded two-pass benchmark](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/tree/2c7bbb5). Use the [verification commands](verification.md) to measure a new run. On reference sand the lip handled 527.39 kg, including 6.53 kg spilled. The two dumps added 520.86 kg beyond y = 2 m. The bucket and air were empty at the end. Use `Dig.earthwork()` to distinguish cumulative flow through the lip from the final change in each column.

After travel, cells that lost soil were down 605.65 kg. Cells that gained soil were up by the same amount, including 84.79 kg gained outside the receiving area. Steel pushing, slope relaxation and repeated handling can all change these totals. Shortening of the soil columns removed 92.6 L of bulk volume before driving and 360.1 L by the end, without removing that mass. Summing surface depressions alone would overstate excavation.

### Independent physical comparisons

- **Buried steel.** Hold the bucket still with its mouth up and its wrist at 750 and 700 mm above grade. Clip each upward-facing triangle to the bed and integrate soil weight over its horizontal projection. This gives downward forces of 69.37 and 331.42 N. Doubling the density while holding all stiffnesses fixed isolates the same contribution in the solver. At 25 mm spacing the additional forces were 69.40 and 331.49 N. This checks integration of the assumed cover pressure. It cannot establish how real soil bridges an opening.
- **Support.** Hold a loaded patch at 80 mm penetration for one second on a fresh bed. Loose, reference and dense sand settled at 73, 99 and 160 kPa, within 0.1 Pa of the yielded spring prediction `(yield + hardening × depth) / (1 + hardening / stiffness)` before rounding. A [150 mm plate on moist sand, Table 5 and Figure 7](https://repository.up.ac.za/bitstreams/f2af4e25-de7e-45cc-80ab-e76b68255216/download#page=14) produced 64 to 671 kPa at that depth across five preparations. The simulated range misses much of that variation. The columns omit plate-size and moisture effects.
- **Cutting.** A [39 mm blade in glass beads, Figures 3 and 4](https://crablab.gatech.edu/pages/publications/pdf/PhysRevE.89.042202.pdf#page=4) encountered peak forces of roughly 15–30 N. With packing fractions 0.58–0.62, grain density 2,510 kg/m³, depth 75–95 mm and an assumed 30° friction angle, scaling the model’s passive lip force to that width gives 4.7–8.1 N at both 20 and 80 mm/s. This simple pressure law misses the measured peak and sensitivity to packing. The narrow blade and the bucket differ in geometry and side effects.
- **Hydraulics.** At 16 MPa and 50 mm/s, two seals on a 40 mm rod produced approximately 1,195 and 285 N of friction in [Figure 9](https://link.springer.com/chapter/10.1007/978-3-031-84505-5_6), or about 60 and 14 W respectively. The [seal tables in v1.0.0](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/blob/v1.0.0/src/hma/machine/cylinders.py) reproduce those readings. The world circuit has joint damping but no explicit seal friction or breakaway pressure. Rapid alternating valve commands exercise the energy balance without establishing real valve response.

These comparisons expose limits. Neither the soil nor the hydraulics were fitted to these experiments.

### Uniform materials

Select one [material](../src/hma/world/material.py) per run with `--material`. The table reports the earlier [uniform material comparison](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/tree/2c7bbb5) with several assumptions changing together. The machine and commands stay fixed. All loads are measured at the start of each swing at 256 Hz on 25 mm cells.

| Material | Density (kg/m³) | Friction angle | Steel friction | Cohesion / adhesion (kPa) | First carry | Second carry | Total cut | Spill | Final residue |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sand` | 1,600 | 30° | 0.289 | 0 / 0 | 324.2 kg | 196.7 kg | 527.4 kg | 6.5 kg | 0.0 kg |
| `loose-sand` | 1,440 | 28° | 0.25 | 0 / 0 | 320.7 kg | 180.4 kg | 541.5 kg | 40.5 kg | 0.0 kg |
| `dense-sand` | 1,740 | 36° | 0.36 | 0 / 0 | 293.2 kg | 220.8 kg | 514.0 kg | 0.0 kg | 0.0 kg |
| `gravel` | 1,850 | 39° | 0.40 | 0 / 0 | 288.0 kg | 227.7 kg | 515.7 kg | 0.0 kg | 0.0 kg |
| `cohesive` | 1,700 | 26° | 0.30 | 2.5 / 0.5 | 342.9 kg | 225.4 kg | 567.2 kg | 0.0 kg | 1.1 kg |
| `clay` | 1,760 | 19° | 0.24 | 6 / 1.5 | 377.9 kg | 248.3 kg | 612.7 kg | 0.0 kg | 13.5 kg |

Values are rounded independently. The second carry includes any residue from the first dump. The model lets the lip retain a small sticky load. The same dump command clears the sand and leaves 13.5 kg of clay. At the start of the first retraction another 0.87 kg of clay was still falling. An inverted mouth can still discharge the residue.

Loose and dense sand densities approximate the dry unit weights in [FHWA Table 5-9](https://www.fhwa.dot.gov/engineering/geotech/pubs/05037/05a.cfm) divided by gravity. [Aggregate shear tests](https://www.fhwa.dot.gov/publications/research/infrastructure/structures/bridge/13068/index.cfm) and [soil bin measurements](https://cigrjournal.org/index.php/Ejounral/article/download/601/595/0#page=4) illustrate the kinds of measurements needed to identify friction, cohesion and adhesion. The combinations here, including stiffness and yield pressure, are illustrative. No matched excavation measurements establish these loads. The model omits pore pressure, water flow and time-dependent clay behaviour.


### Choosing the grid and timestep

The default uses 25 mm cells and 256 physics steps per second. Repeat the reference script from Python with `Dig(dx=0.025, hz=256)` from [hma.world.dig](../src/hma/world/dig.py). Set `device="cpu"` for the CPU reference. With distributed discharge and a shared steel contact footprint, the [candidate comparison](verification.md) on CUDA gave the following results on sand. The difference is relative to the second load at 1,024 Hz.

The [original comparison](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/tree/2f90234) measured the peak force after adding the carried soil’s weight and before adding payload inertia. This also applies to the interrupted trial below. Current runs subtract the weight from the vertical force before taking the magnitude of the lip and shell force. The machine still feels the full load. The old peak alone cannot tell us the corrected peak, which may occur at a different step.

The table, the paragraph after it and the entry and clearance figures below also come from before the valves were metered for the speed the piston reaches. With that correction, the same four digs in table order held 307.0, 308.8, 310.4 and 310.9 kg on the first pass and 200.4, 205.9, 205.5 and 205.0 kg on the second. The second loads differ from the finest run by -2.2%, +0.5% and +0.2%. Since 50 mm columns meet steel, slides and landings in [contact cells](#how-the-machine-interacts-with-soil), the same digs held 309.6, 308.8, 310.2 and 310.8 kg on the first pass and 205.5, 203.6, 204.2 and 205.0 kg on the second. Those second loads differ by +0.2%, -0.7% and -0.4%, and total cut by at most 0.7%.

| Steps/s | Cell | First load | Second load | Total cut | Positive motor work | Peak with weight | Second load difference |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 50 mm | 319.3 kg | 185.9 kg | 511.7 kg | 194.1 kJ | 21.48 kN | -8.2% |
| 256 | 25 mm | 322.0 kg | 193.0 kg | 521.4 kg | 195.2 kJ | 20.93 kN | -4.7% |
| 512 | 25 mm | 316.6 kg | 200.4 kg | 523.7 kg | 195.6 kJ | 21.16 kN | -1.1% |
| 1,024 | 25 mm | 314.2 kg | 202.5 kg | 523.6 kg | 195.7 kJ | 21.18 kN | Reference |

The default run delivered 515.0 kg. The interrupted trial stopped with 218.6 kg held and 149.6 kg in flight. Its 50 mm and 25 mm results differed by less than 1.2% in cut, release, carried mass, positive work and peak force including weight.

The finer spatial check pushes steel and the lip through local patches at 256 Hz. No soil slides there on any grid, so the trench walls stand until the steel moves them. All 23 measurements on the 25 mm grid passed against 12.5 mm cells. The translated push required 516.7 J against 569.6 J (9.3% low). The repeated 30° and 45° pushes required 122.6 J in both cases against 116.9 and 115.1 J (4.9% and 6.5% high). The largest interpolated cheek depth was 37.2 mm. Sampling only the nearest column gave 93.6 mm during the 30° reversal, with at most 10.4 cm² above 50 mm in that pass. The largest wall profile RMS difference was 7.8 mm, with a pointwise difference of up to 49.0 mm. These comparisons cover the measured paths and offsets. They do not establish pointwise agreement at a sharp edge.

At 50 and 100 mm, every moved mass and peak force passed. Work missed the 10% limit once, on the translated push at 100 mm (11.2% low). Interpolated overlap passed 50 mm in four passes at 50 mm, by up to 17.8 mm over 6.6 cm² on the 45° push. Those turned walls start as 50 mm steps. A 12.5 mm grid that starts from the same steps gives the same overlap. In whole digs at 50 mm the peak interpolated depth also passes the limit, at 61 mm in the scripted dig and 51 mm in the interrupted one, so both set `inspect_wall`. Each time a single contact cell of uncut soil stays up against a cheek at the edge of the trench. It holds less than 20 g, and the steel passes the limit there at one or two sampled points for less than a fifth of a second. Repeat disputed cases at 25 mm. See [wall contact and grid sensitivity](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/169).

**Entry and clearance.** At 256 Hz on 25 mm cells the teeth entered 6.2° and 11.0° from their direction of travel. The deepest cheek vertex against its nearest column reached 48.6 mm at frame 319 on the first pass and 45.7 mm at frame 1123 on the second. Against the interpolated bed, the cheek peaks were 31.3 mm at frame 319 and 31.8 mm at frame 1151. The back reached 26.3 mm against the interpolated bed. Live checks also sample face interiors each physics step. The 32 Hz replay can only check the recorded instants.

### Earlier reference measurements

The next table and its accompanying checks describe the [earlier CUDA baseline](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/tree/2c7bbb5) on sand. Each load is the mass retained through that swing. The last column compares the second load with the finest run.

| Steps/s | Cell | First load | Second load | Total cut | Positive motor work | Peak resistance | Second load difference |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 100 mm | 312.8 kg | 151.4 kg | 469.5 kg | 192.9 kJ | 25.79 kN | -27.3% |
| 256 | 50 mm | 321.5 kg | 184.2 kg | 512.1 kg | 193.8 kJ | 23.91 kN | -11.6% |
| 256 | 25 mm | 324.2 kg | 196.7 kg | 527.4 kg | 194.9 kJ | 23.86 kN | -5.6% |
| 512 | 50 mm | 317.5 kg | 191.5 kg | 515.7 kg | 194.1 kJ | 24.00 kN | -8.1% |
| 512 | 25 mm | 318.3 kg | 205.4 kg | 530.5 kg | 195.1 kJ | 23.84 kN | -1.4% |
| 1024 | 50 mm | 315.4 kg | 197.3 kg | 519.6 kg | 194.5 kJ | 24.03 kN | -5.3% |
| 1024 | 25 mm | 315.7 kg | 208.3 kg | 531.0 kg | 195.2 kJ | 23.94 kN | Reference |

Peak resistance is the magnitude of the lip and shell force with the carried weight and payload inertia removed. Motor work sums positive joint torque times displacement over individual drives. Lowering and braking cannot cancel work in this column.

**Resolution limits.** The 100 mm grid misses the second load by 27.3% against the finest case. At 50 mm and 256 Hz the gap is 11.6%. At the default 25 mm and 256 Hz the first and second loads are within 2.7% and 5.7% respectively. The finest comparison uses the same cell width, so it only tests time refinement. Across eight positions and orientations including fractional cell offsets and turns from −15° to 45°, the default loads ranged from 322.8 to 325.1 kg and 195.5 to 197.3 kg.

In separate heel pushes, repeat the same 250 mm path twice at 1 m/s in both longitudinal and lateral directions and on a diagonal. At 256 Hz, the first lateral push displaced 16.53, 12.13 and 11.16 kg at 100, 50 and 25 mm. On the second push those amounts were 1.75, 1.78 and 1.66 kg. The corresponding peak forces on the second push were 3.91, 4.75 and 5.54 kN. The small second pass remains sensitive to cell width. These five directions were checked at 256 and 512 Hz.

**Controls.** Removing soil ahead of the bucket lowered the boom head pressure at the first swing from 8.69 to 7.07 MPa. Restoring the ground ahead of the tracks just before driving reduced peak absolute roll from 4.05° to 0.19°. Both tracks stayed loaded. The base moved 0.29 mm horizontally before commanded travel, then finished 7.68 m forward of its start.

**Accounting.** Across seven CUDA runs and the default CPU reference on sand, the discrepancy between net ground mass change and material carried or in flight stayed below 0.000014 kg. Cumulative excavation equals carried, released and spilled material to within 0.000001 kg. No impact required unpaid work on that script. At the default settings, CPU and CUDA differed by less than 0.015 mm per base position component and 0.006° per attachment joint over 72 s. The second loads differed by 0.0042 kg.

Peak shaft demand stayed below 44 kW. The largest rolling 250 ms hydraulic energy discrepancy on CUDA was below 0.21% at 256 Hz and 0.013% at 1,024 Hz. During travel, machine and estimated bed spring energy less motor work plus joint damping fell by 27.1–28.3 kJ. The largest positive 250 ms change sampled at 32 Hz was below 0.13 J. This mechanical check covers travel only.

**Tested range.** The coupled evidence covers a 12 t machine, two cuts on a level 20 m square bed, six uniform materials, a 0.75 m/s drive command and a stop. The two sand cuts target 100 and 240 mm depth. Separate tests exercise a full 720 kg sand load, 5° and 10° grades, locked, braked and free belts, sideways grading, short reversals and rapid valve changes. These separate tests do not establish that the machine can dig on a grade with a full bucket. The bed boundary, 60° tilt and clearance stops are rejection limits. They do not establish safe working loads. See [soil limits](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/164) and [hydraulic assumptions](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/158).

### Time a batch on CUDA

The [batch](../src/hma/world/batch.py) keeps pressure control, pump allocation, chamber integration, soil and machine dynamics on the GPU. It sends commands and checks for solver errors once per block. On soil, launches that each touch one site are [joined](../src/hma/world/fuse.py) into a few kernels with the same operations, which spares the card most of its starts and waits. A joined step must give the same bits as [separate launches](../tests/test_world_fuse.py). The viewer reads one world back for display. To time a headless batch, run this from Python with the GPU extra installed.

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

The 8 GB RTX 2060 Super ran the full 72 s sand script at 256 Hz on 25 mm cells. The table uses one warm-up and one timed schedule per batch. These timings precede the interrupted-pull correction and include a small neural network that is no longer timed. Each world followed the same commands and finished at 7.684 m with 527.39 kg excavated. Use multiple repeats as above to measure run-to-run variation.

| Worlds | Decisions/s across all worlds | Decisions/s per world | Minutes per million decisions | Sampled GPU use |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 45.7 | 45.7 | 364.5 | 1,224 MiB |
| 8 | 246.4 | 30.8 | 67.6 | 1,608 MiB |
| 64 | 546.7 | 8.5 | 30.5 | 4,904 MiB |

Only the 64-world batch met the one-hour budget. Parallel execution trades slower progress in each world for more decisions overall. Memory samples include other uses of the device and can miss allocation peaks.

The [timing code](../src/hma/world/throughput.py) includes masked resets and the check for solver errors each decision. Sensors, rendering, rewards and any policy are excluded. This measures the cost of scripted simulation.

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
- The [circuit](../src/hma/world/hydraulic.py) admits oil during motion. It meters oil for the speed expected at the end of the step, going by the last change in speed, and predicts the mean pressure from that. Then it updates storage using actual displacement. Metering for the speed at the start of the step left accelerating cylinders short of oil, so a loaded bucket fell several degrees further behind at 256 Hz than at 1,024 Hz. Both steps apply the same inlet limit. Excess flow returns to the tank if it would charge a port above supply pressure. Work here uses torque times actual angular displacement. The independent motor comparison below uses midpoint speeds. Controls and pressures run on the CPU for both backends. CUDA steps the rigid bodies.

### What the checks show

An [ideal bucket cylinder](../tests/test_world_chambers.py) at 60 L/min against 60 kN extended at 0.127 m/s and retracted at 0.250 m/s. Each 855 mm stroke delivered 51.3 kJ. In the assembled machine, a sustained curl command drove the bucket to 143.12° against the compliant 143° stop. Pressure reached 34.3 MPa while flow fell effectively to zero. These checks cover arithmetic and conservation. They cannot establish actual valve behaviour.

In the simultaneous test at 256 Hz, travel alone covered 1.08 m by 1.5 s. Adding the raise and swing left 0.54 m. Reducing the shaft limit to 40 kW left 0.36 m. Giving the boom priority increased its mean inlet flow from 60 to 67 L/min between 0.25 and 1.5 s and reduced travel to 0.52 m. After braking, all three cases reached the raised boom target with spare supply. In a separate skid turn, adding the same motions reduced base rotation speed at 1.5 s from 0.42 to 0.24 rad/s.

The [whole-machine checks](../tests/test_world_hydraulic.py) cover 15 s on CPU and CUDA at 256 and 512 Hz. At 256 Hz on the CPU, the ordinary run braked after 1.54 m, rolled another 0.248 m, swung 90° and lowered the tip by 0.992 m. Both tracks stayed down and the tool stayed clear. The overload lost right-track support by 10 mm at about 12.65 s and struck the pad at about 13.84 s. No attachment stalled at relief before lift. The power limit does not keep the machine upright.

The ordinary CPU run at 256 Hz used 99.0 kJ of shaft energy. On a 10° rigid grade the [parked belts](../tests/test_world_brake.py) rolled less than 0.04 mm each between 1 and 2 s. The base still slid 2.1 mm over that interval. Small positive flow requests can set the common pressure, so CPU and GPU differences can change pump losses. Treat short transients, skid turns, relief timing and the simulated load split as uncertain. There are no matching machine pressure and flow measurements here. The tests give no field performance or safe load rating.

### Reading a recording

Hydraulic recordings extend the rigid cycle archive below. The extra fields are `combined`, `power` in watts, the port `priority` mask and `oil`, one structured sample per frame. Ports run in swing, boom, arm, bucket, left and right order. The first face expands with cylinder extension or positive motor rotation. Pressures and valve commands are gauge Pa, flows are m³/s (subtract bypass from pump flow for inlet delivery), shaft and loss are W, stored energy, interval work and residual are J, and volume error is m³. Each command and flow belongs to the interval ending at the recorded state. Replay restores samples directly.

Before playback the [rigid cycle reader](../src/hma/world/cycle.py) reconstructs work from torque and joint travel, stored energy from port pressures and the energy residual from the shaft, losses, work and change in storage. It rejects inconsistent records and checks the 1 mL cumulative limit against both recorded volume errors and the balance of net port flow, motion and compression. If the records agree but the cycle residual exceeds 2% of shaft input, replay warns and identifies the worst interval. Keep the failing run for inspection. The 32 Hz excavation archive lacks the intervening samples for this calculation.

To run the same pressure requests through physics again, pass each saved `command` after the initial frame to `Cycle.drive(None, None, None, valves=command)` on a fresh matching hydraulic cycle.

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

The [machine mass sources](machine.md#mass) explain the proxy split and fluid estimates. The 9,500 kg basic machine leaves 280 kg after fitting the front equipment to reach 12,000 kg. This model allocates that allowance to fuel and an operator. Adding separate oil and coolant estimates would exceed the stated operating mass by 147 kg. The allocation and internal equipment locations remain uncertain.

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
