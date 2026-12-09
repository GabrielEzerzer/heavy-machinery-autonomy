# The machine

The cylinders, the machine standing and driving on rigid ground, its collision shapes and slung load, and the conventional base controller that follows bucket paths through the hydraulics.

## Cylinders

`hma.machine.cylinders` holds the boom, arm and bucket cylinders: their mounting pins in the model's link frames, their sizes and relief pressures, and each cylinder's length and lever arm (the rate of change of length with joint angle) as functions of the joint angle. The bucket cylinder works through the bucket's four-bar linkage, so its lever arm varies most. `python -m hma.machine.pins <zx120_ros checkout>` rebuilds the pin table from the source model: pins from its `zx120.xacro` before commit 31e8ae6 (the cylinder joints were later removed), the two rod-end pins and both link lengths fitted on its meshes. The boom's two cylinders sit 0.273 m either side of the boom's centre plane, where the pins in the table lie: the clevises on the upper structure (0.2728 m) and the eyes of the source's two-cylinder boom mesh (0.2728 m at the barrel, 0.2739 m at the rod) agree, and the rod eyes fall within the pin bosses on the boom. `python -m hma.machine.statics` prints the comparisons below. The simulation applies these limits through the oil: the chamber pressures times the piston areas, through the lever arms, are the joint torques (see [Hydraulics model](hydraulics.md#hydraulics-model)).

| Cylinder | Count, bore, rod | Head / rod area | Stroke over the joint range | Lever arm over the range |
|---|---|---|---|---|
| Boom | 2 × 105 mm, 70 mm | 173.2 / 96.2 cm² (1.80) | 1.506–2.459 m (0.953 m) | 0.272–0.571 m; extending raises |
| Arm | 1 × 115 mm, 80 mm | 103.9 / 53.6 cm² (1.94) | 1.652–2.811 m (1.159 m) | 0.279–0.666 m; extending crowds |
| Bucket | 1 × 100 mm, 70 mm | 78.5 / 40.1 cm² (1.96) | 1.358–2.213 m (0.855 m) | 0.096–0.391 m; extending curls |

**Seal friction.** Each cylinder's rod and piston seals drag against its motion with a Coulomb force, applied as MuJoCo friction loss on the joint (the force times the lever arm), so a stopped cylinder stays put while the force needed to move it is below the seals' drag. The force comes from measurements on a 40 mm chromium-plated rod at 6.3, 11 and 16 MPa and 50, 150, 300 and 450 mm/s ([Knuuti and Calonius][seals], Fig. 9, read from the plots, the mean of instroke and outstroke). The rig holds two opposing seals, and the chapter takes "the friction value for a seal" as "a sum of its instroke and outstroke friction", so each plotted value is two seal passes; one seal moving one way is taken as half of it. That assumes the two directions are equal, which the rig cannot separate (outstroke read on average 45 N higher). The rod also runs in polymer guide rings with no side load, so their drag is inside the figures. A polyurethane U-ring, 630 to 1,195 N as plotted, is the rod seal, at the rod chamber's pressure, and a PTFE-bronze seal with an O-ring, measured as a rod seal, 120 to 315 N as plotted, stands in for the piston seal, at the pressure across the piston. Each is scaled from the test rod by the seal's circumference (rod or bore diameter over 40 mm, times the number of cylinders).

Outside the measured pressures the source has no data. Within them, friction rose with pressure for every seal, speed and rod coating, because "the contact area between the seal and the rod increases with increasing pressure"; the PTFE-bronze seal rose almost linearly and the U-ring flattened above 11 MPa. Below 6.3 MPa the table is extended along its 6.3 to 11 MPa slope down to zero pressure, where what is left is the seal's own fitted preload, 241 to 352 N for the U-ring and 26 to 150 N for the PTFE-bronze seal as plotted, never below zero. This follows the O-ring handbook's split of running friction into a part from the seal's compression and a part proportional to pressure ([Parker O-Ring Handbook][parker]); that the U-ring and the O-ring-energised PTFE seal behave the same way is assumed. Above 16 MPa the table is extended along its 11 to 16 MPa slope, also assumed. Speed is held at the table's edge below 50 and above 450 mm/s. An earlier version held the pressure edges too, on the reasoning that real seals do not drop their friction outside the test range; at low pressure that was backwards, since friction falls with pressure, and it gave a boom with both chambers at tank pressure the drag of 6.3 MPa, 3,220 N.

With both chambers at tank pressure the boom, arm and bucket seals now drag 593, 337 and 295 N. Extending at main relief, against the rod side at tank, they take 0.28 to 0.39% of each cylinder's force (the lower end at 150 mm/s, where the table dips); retracting at main relief, against the head side at tank, 1.0 to 1.6% of the force on the annulus (the higher end at 50 mm/s, the lower at 450 mm/s). Both are inside the up to 4% of nominal force the same chapter cites for large cylinders. The seals take 0.2 to 0.3% off the bucket and arm stall torques and 0.3 to 0.5% off the boom's lift capacity. Each drawn machine scales the table by 1.0 to 1.4 (see the table of drawn effects). The seal types and the scaling by circumference are assumed; the source measured one rod size.

Sizes and the main relief pressure, 34.3 MPa, are from the [ZX120 spec sheet][zx120]. The overload (port) reliefs, 37.3 MPa on the boom, arm crowd and bucket curl sides and 39.2 MPa on arm out and bucket open, and the main relief's tolerance of +2.0/−0.5 MPa are from a repair manual's listing of the ZX110 to ZX135 technical manual ([listing][zxman], unverified against the manual). Strokes are not published; each range's retracted length exceeds its stroke by 0.49 to 0.55 m, which fits one cylinder.

A joint's torque limit is the cylinder's force at a relief pressure times its lever arm: pressure × head area pushing, pressure × rod area pulling. The two directions differ by the area ratio, and both vary with the lever arm. Moving one pin 1 cm in its worst direction changes the lever arm, and the torque limit with it, by at most 1.29 cm on the boom (3.5% at 44°), 1.33 cm on the arm (3.4% at 30°) and 1.15 cm on the bucket (6.1% at full open, 4.7% at full curl). A 1 cm error in either bucket link length changes the bucket lever arm by up to 2.8 to 4.7%, depending on the link and the sign of the error. A wrong overload relief setting changes only how hard a held joint resists before it gives way, by up to 14% over the main relief. At main relief, in kN·m, with the positive direction lowering the boom, crowding the arm and curling the bucket:

| Joint | Angle | + direction | − direction |
|---|---|---|---|
| Boom | −70°, −32°, 6°, 44° | 90, 163, 187, 122 (rod side) | 162, 294, 337, 220 (head side) |
| Arm | 30°, 71°, 111°, 152° | 140, 236, 201, 99 | 72, 122, 104, 51 |
| Bucket | −33°, 26°, 84°, 143° | 50, 105, 69, 26 | 26, 54, 35, 13 |

Comparisons with the spec sheet, from `python -m hma.machine.statics`:

- **Digging forces** ([ISO 6015][iso6015]: the force at the bucket teeth at the position of greatest moment, at relief pressure). Bucket: 105.4 kN·m at the model's 1.230 m tip radius is 85.7 kN, against 86 kN (SAE) and 99 kN (ISO) on the spec sheet; 99 kN would need a radius of 1.064 m. Arm: 237.1 kN·m over 3.680 m from the arm pivot to the tip is 64.4 kN, against 65 kN (ISO) and 63 kN (SAE). The spec sheet does not say what makes its ISO and SAE figures differ.
- **Lift capacity**, without bucket, 2.52 m arm, at the bucket pin. The chart's ratings are 87% of hydraulic capacity or 75% of tipping load, whichever is less (ISO 10567). Where the chart marks a rating as hydraulically limited, 87% of the model's hydraulic capacity is within +0.6% to +5.5% of it: 3,425 against 3,350 kg (4.5 m high, 4.5 m out), 5,507 against 5,460 (3.0, 3.0), 4,138 against 4,070 (3.0, 4.5), 7,941 against 7,890 (1.5, 3.0), 7,044 against 6,730 (ground, 3.0), 4,883 against 4,630 (−1.5, 1.5), 8,851 against 8,540 (−3.0, 1.5) and 7,526 against 7,340 (−3.0, 3.0). Boom raising limits most points; the arm limits the three close to the machine, with its cylinder at main relief.
- **Tipping**, for the undercarriage: 75% of the model's tipping load is within −2.7% to +2.1% of every tipping-limited rating on the chart, over the front and over the side. [Machine on the ground](#machine-on-the-ground) lists each entry. The tipping lines come from the track model: x = ±1.44 m through the idler and sprocket centres, and y = ±1.065 m along the line where the rollers meet the track links ([ISO 10567][iso10567]). The masses are those in the model, 11,600 kg without the bucket. The two points 1.5 m out lie inside the front tipping line, so no load there tips the machine forward.

**Propping.** Pushing the boom down with the bucket on level ground ahead of the tracks lifts the front of the tracks wherever the tip is 2.5 to 8 m ahead of the swing centre, with the boom at main relief and the arm and bucket held at main relief. At the best pose for each reach the joints hold 1.29 times the tip force that lifts the front at 2.5 m (arm-limited), 2.03 times at 3 m (bucket-limited), 2.09 times at 3.5 m (arm-limited) and 1.66 to 1.90 times from 4 to 8 m (boom-limited). For example, at 5 m the joints hold 52.7 kN and lifting needs 29.4 kN. Holding the arm and bucket at their overload reliefs instead raises the margin by at most 0.17 close in and by at most 0.01 from 4 m out. The earlier speed-command model, which capped each joint's torque directly, gave margins of 2.5 to 3.7 times. These margins are static calculations. In the simulation the bucket meets the ground through the oil. On a free machine, from the pose (swing 0, boom −0.5, arm 1.6, bucket 1.0), the boom is driven down at 0.6 of full command while the arm is let out at 0.15, so the tip stays where it landed: it creeps at about 0.7 mm/s, against 132 mm/s with the boom alone over 2 to 8 s. On the nominal machine the bucket touches the ground on every step from 1 s to 10.6 s; at 9 s the machine is tilted 40°. Up to 9 s its friction uses 0.08 to 0.71 of the 0.5 × normal force available, and its reaction over each 0.1 s from 1 s is within 0.3% of hand statics (0.999 to 1.002). The pump peaks at 15.8 MPa. The tip starts to slide at over 10 mm/s at 11.0 s, with the machine tilted 52°. With the boom alone the tip slides and hops (see *Sliding contact hop* under Contact). Left to run, the machine tilts back about the rear edge of its tracks, and geometry sets where it stops. The valve keeps lowering the boom, below relief, until the boom reaches its lower stop (0.768 rad). Driven at 0.6 of full command or at full command, the nominal machine comes to rest at 58.7° on the rear edge of its tracks, which carry 107.0 kN, and the bucket, which carries 10.7 kN. The upper structure carries nothing at rest. At 0.6 of full command it never touches the ground, the tilt peaking at 59.3°. At full command the machine overshoots to 60.8°, and the counterweight strikes the ground with up to 439 kN between 59.9° and 60.8°. Nothing in the simulation breaks, but a strike like that would damage a real machine, so the propping environment ends an episode at one: its `contact` early end covers the counterweight, and its `tilt` early end at 35° comes long before (see *Early ends* under Propping environment).

Left out, with what each would change:

- **Geometry.** The source model's two versions place the boom pivot 11 cm apart; the pins follow the meshes, which sit 1.5 to 4.5 cm from the model's joints. The bucket's H-link length, fitted on its mesh at 0.4656 m, is uncertain by about 5 mm.
- **Friction.** The rod seal stands for the whole rod end. A real rod end also carries a buffer seal and a wiper beside the rod seal ([Cat seal kits][catseals]), and no friction figures for either were found ([issue 63](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/63)). The measured figures include guide rings with no side load; the extra drag of wear rings under side load, as a bending load puts on a cylinder, is not modelled, and neither is friction in the pins. The seal friction has no breakaway peak above the sliding value and no dependence on direction, temperature or wear. It is held at its 50 mm/s value below that speed, where the source has no data and real seals rise towards breakaway, and extended along the table's own slopes outside 6.3 to 16 MPa. The rod and piston seal types are assumed.

## Machine on the ground

`hma.machine.mass` builds each body's mass, centre of mass and inertia from its parts. `hma.machine.tracks` stands the machine on two tracks of road wheels and replaces `mujoco.mj_step` with `tracks.step`, which shares the engine's travel power between the drives and then calls `mj_step`. `hma.machine.ground` builds rigid ground from MuJoCo primitives and draws it from a seed. `hma.machine.collision` gives every link collision shapes, and `hma.machine.load` hangs a concrete block from the bucket on a sling. MuJoCo's own collision finds every contact, and its own solver resolves them; nothing is computed by hand. `python -m hma.machine.measure` prints the tipping table and `python -m hma.machine.throughput` the speeds below.

**Mass.** The model weighs the published operating weight, 12,000 kg, with 500 mm shoes, the 2.52 m arm, a 0.45 m³ bucket and the 2,450 kg counterweight ([spec sheet][zx120]).

| Part | Mass, kg | Source |
|---|---|---|
| Counterweight; boom with arm cylinder; arm with bucket cylinder; bucket | 2,450; 1,220; 600; 400 | [ZX120 spec sheet][zx120] |
| Fuel, 250 L | 205 | Tank size from the [spec sheet][zx120]; diesel at 0.82 kg/L, assumed |
| Operator | 75 | Assumed, the usual operating-weight convention |
| Track chains with 500 mm shoes, both sides | 1,540 | [Cat 313 GC spec sheet][cat313], a 13 t machine with the same 1,990 mm gauge and shoe width |
| Two boom cylinders | 240 | [Cat 313 GC spec sheet][cat313] |
| Lower frame with rollers; swing frame; rest of the upper structure | 2,089; 989; 2,193 | The remaining 5,270 kg, split in the Cat 313 GC's proportions (2,620, 1,240 and 2,750 kg) |

Hitachi's own figures disagree by 147 kg. Its basic machine (9,500 kg) and front (2,220 kg) leave 280 kg for fuel, oils, coolant and operator. Item by item those come to 427 kg: fuel 205, hydraulic oil 113, engine oil 14, coolant 20 and operator 75, at assumed densities. The model keeps the 12,000 kg total.

Within each body the parts are boxes, rings, rods, points and thin shells at estimated positions:

- the upper structure: engine, pumps, tanks, valve, swing drive, batteries and cab;
- the lower: travel motors, idlers, seven rollers a side ([spec sheet][zx120]), carrier rollers, side frames and the two track loops;
- the boom, arm, bucket and covers: shells on their meshes.

The boom cylinder barrels (65/120 of the cylinder mass, assumed) ride on the upper structure and the rods on the boom, between the pins in `cylinders`. The bodies come to:

| Body | Mass, kg |
|---|---|
| Lower | 3,629 |
| Upper | 6,041 |
| Boom | 1,330 |
| Arm | 600 |
| Bucket | 400 |

Only the masses from the spec sheets are sourced. The positions of the other parts are estimates, and the lift chart below is the check on them. The collision shapes below carry no mass.

**Tracks.** Each track is:

- nine road wheels hinged to the lower frame, 0.36 m apart over the 2.88 m tumbler distance ([spec sheet][zx120]). They are the sprocket with its travel motor at the rear (180 kg), seven rollers (22 kg each) and the idler at the front (100 kg). Each is a cylinder of radius 0.35 m, estimated from the 0.79 m track height, and 0.14 m wide;
- eight belt rollers, one midway between each two wheels: cylinders of the wheels' radius and width, 0.1 kg each (assumed), whose bottoms sit 0.2 mm above the wheels' bottoms. They stand for the belt's lower run between the wheels. On flat ground they touch nothing; where a bump, kerb or edge rises between two wheels they carry the track;
- a joint coupling that turns all nine wheels and eight belt rollers with the sprocket, so the bottom of the track moves as one belt;
- three massless shells: a box over the 500 mm shoe between the tumblers, from 6 cm above the ground (the link band) to the top of the track, and a cylinder of the shoe's width at each end. The shells meet kerbs, step faces and the track's outer faces wherever a wheel or belt roller cannot reach.

MuJoCo has no belt contact, which is why the tracks are wheels. A wheel turning on its axle gives a contact point that moves with the belt. The track rolls on flat ground with no drag and slides only when it slips, and each wheel's bottom is a support point MuJoCo finds by itself. The belt rollers do the same between the wheels: their contact points move with the belt, so their friction acts across the track and, along it, against slip relative to the belt, and no part of the track carries load without friction. They replace a thin box fixed to the frame under the rails, which was frictionless because friction on a part fixed to the frame drags on the ground instead of rolling: set down with that box on a 0.15 m kerb under its tracks on a 15° slope, the machine slid 0.69 m and was refused as not at rest, and on a 0.12 m bump on 20° it slid 1.04 m, well below the 29.5° friction angle. With the belt rollers it holds over both up to 0.97 of the friction angle, along and across the slope, and slides above it, as on flat ground (see **Checks**).

The wheels' width sets the side tipping line. It lies where the rollers meet the track links, 7 cm either side of the track centre, which is the side tipping line of [ISO 10567][iso10567]. The 7 cm is fitted: it is the value at which the model's side ratings match the lift chart (below), and it also sets the wheels' 0.14 m width. The side rows of that comparison are therefore fitted and checked on the same data; the front rows, within −2.0% to +1.5% with nothing fitted, are the independent check. The front and rear tipping lines are the end wheels' axles, 1.44 m either side of the swing axis. The lower frame weighs 2,759 kg, the 18 wheels 868 kg and the 16 belt rollers 1.6 kg, together the 3,629 kg in the table above. The drawn crawler mesh is 2.89 m wide and 0.88 m tall, where the collision shapes span the 1.99 m gauge plus the 500 mm shoes, 2.49 m, and the 0.79 m track height: the drawn tracks stand 0.2 m outside what collides on each side and 9 cm above it. `MachineBody.plan_radius` in `hma.task` reads the drawn meshes, so its clearance checks use the wider figure.

Each wheel, belt roller and shell is in an explicit contact pair with every shape of its machine's ground: condim 3 for the wheels and belt rollers, so they carry friction, and condim 1 for the shells, which push but do not grip. MuJoCo sets each contact's stiffness from an estimate of the constraint's own inertia, which it takes from the inverse weight of the touching body at the model's reference pose (`body_invweight0`; [Computation, soft constraints][mjsoft]). For the road wheels that estimate ran from 1.97e-4 to 3.86e-4, so wheels pressed in equally carried loads up to 29% off a straight line along the track: standing on flat ground the front wheel carried 3,499 N where a straight line gives 4,852 N. `even_track_stiffness` sets the inverse weight of every wheel and belt roller of a machine to their mean, after every `mj_setConst`, so each contact is equally stiff and the wheel loads fall on a straight line, 7,674 N at the rear to 4,852 N at the front on the left track standing on flat ground. Turning rates move with it, by −2.4% to +18.5% on flat ground and by −55% to +29% on a 10° slope against the uneven estimate (see **Left out**); the hop stays within the same bounds. The pairs use `solimp` (0.999, 0.999, 0.001). With both impedances equal a contact is equally stiff at every overlap, and the width does nothing; the tests hold a wheel's overlap under 10 µm standing and when pushed sideways with 120 kN. They also use friction damping `solreffriction` (0, −40), for the reason under **Friction cone**.

**Drive.** Each track's sprocket is driven through a travel valve built like the joint valves:

- **Commands:** the `travel_left` and `travel_right` actuators take a belt speed in m/s, up to 5.5 km/h (1.53 m/s).
- **Force cap:** half the 102 kN maximum traction per track at stall ([spec sheet][zx120]).
- **Power:** the two tracks share the spec sheet's 65 kW net engine power times a drive efficiency of 0.7 (assumed), which is 45.5 kW of positive drive power. `tracks.step` sets each track's cap every step from the power each track used in the last step, so a track that brakes or stands still leaves the other the whole share. The split follows its target with a time constant of 0.1 s (assumed). The cap is an applied force on each drive wheel, set only while the belt runs the way its valve turns, so a belt pushed backwards against its valve gets the valve's hold and nothing more. The force and the split are kept in `MjData`; a bare `mj_step` or `mujoco.rollout` holds the last force and does not update it. Scenes that share one model match scenes on their own models bit for bit when they are stepped in turn on one thread, but not when they are stepped in parallel threads: each step the hydraulics layer writes its machine's oil stiffness into the model's `dof_armature`, and its seal drag and swing brake into `dof_frictionloss`, and puts both back after the step; `ground.settle` writes the arm hold into `dof_frictionloss` too. Two drawn machines driven at random in two threads on one model ended 0.89 to 1.12 (metres or radians) from the same runs on their own models after 10 s, and in three of six such runs MuJoCo stopped with a constraint allocation error (`mj_makeConstraint: nf mis-allocation`), so each thread needs its own model. The tracks and the arm's pumps draw on the engine separately: the tracks' 45.5 kW at the belts and the pumps' 55.25 kW of oil power (65 kW times the pumps' assumed efficiency of 0.85) each take the whole 65 kW from the engine, so travelling while working the arm at full power needs 130 kW of engine power, twice the engine's 65 kW (see **Left out**).
- **Inertia:** each sprocket carries half the track chain mass, 770 kg, as belt inertia.
- **Parking brake:** with zero command the valve holds the belt, through every wheel, up to the same cap. The spec sheet gives a spring-set travel brake but no capacity, so the cap is assumed. A track that brakes while moving fast enough for the power cap to bind brakes harder: the power cap's force on the drive wheel then adds to the valve's hold, for up to 2 × 51 kN minus the power cap, 72 kN at full speed with the whole share ([issue 62](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/62)).

Travel is not in the circuit yet: the travel valves are MuJoCo velocity actuators, limited by the fixed traction and power figures above, and draw no oil from the pumps the arm and swing use. The next slice drives the same two actuators through the hydraulics layer, where travel pressure and motor size set the cap in place of the fixed figures. The hydraulics layer calls `tracks.step` for every physics step it takes, retakes included, and restores the track state with the rest of the scene before a retake.

**Collision shapes.** `hma.machine.collision` cuts each link's mesh into convex regions with planes. Each piece collides as the convex hull of the mesh inside its region:

- 7 pieces on the undercarriage;
- 11 on the upper structure;
- 7 on the boom;
- 2 on the arm;
- 15 on the bucket: its shell in angular sectors, its cutting edge, its two side plates and each of its five teeth.

The pieces are built from the mesh files when a scene loads. They carry no mass and are separate from the visual meshes.

Fit was measured on points sampled every 1 cm over each link's mesh. "Hull beyond mesh" is hull surface lying outside the mesh, so the shape is bigger than the part. "Mesh outside every hull" is part of the mesh with no shape around it. The link meshes do not include the hydraulic cylinders or the bucket linkage. Those are drawn only and have no collision shape; posed on their pins, they stand 18 to 41 cm outside the pieces ([issue 41](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/41)).

| Link mesh | Hull beyond mesh, median / 95th percentile / max | Mesh outside every hull by over 1 cm |
|---|---|---|
| Undercarriage | 1.6 / 8.1 / 25.2 cm | 2.0% of the surface, up to 24.6 cm: the top of the swing bearing, which sits inside the upper structure |
| Upper structure | 0.6 / 12.8 / 40.7 cm | 5.1%, up to 66.6 cm: handrails, mirrors and the engine hood above 1.0 m (see below). None below 1.0 m |
| Boom | 2.0 / 8.9 / 14.2 cm | none |
| Arm | 0.9 / 4.3 / 8.7 cm | none |
| Bucket | 0.6 / 5.9 / 11.0 cm | none |

A test checks every mesh vertex against the pieces and allows only the two uncovered parts named in the table.

Whole-link hulls, the obvious alternative, fill the bucket's mouth and the gaps between links. At three poses inside the joint limits they overlap, where the pieces leave a gap:

| Pair | Whole-link hulls | Pieces |
|---|---|---|
| Bucket and undercarriage | 0.53 m overlap | 0.18 m gap |
| Bucket and upper structure | 0.27 m overlap | 0.09 m gap |
| Bucket and boom | 0.15 m overlap | 0.42 m gap |

Which pairs collide:

- **Against the ground:** the boom, arm, bucket, belly and every upper-structure piece, and the tracks' wheels and shells through their pairs.
- **Against each other:** every piece against every piece of a link that is not its neighbour. That is the bucket against the boom, upper structure and undercarriage; the arm against the upper structure and undercarriage; and the boom against the undercarriage.
- **The load:** its box against every piece of its own machine, and 26 spheres of 5 cm radius against the ground. The spheres sit at the box's corners, edge midpoints and face centres, each inset by its radius.

Filtered out:

- neighbouring links (undercarriage and upper structure, upper structure and boom, boom and arm, arm and bucket), whose joint limits stand in for contact between them;
- pieces of the same link;
- the load's box against the ground, and its spheres against the machine;
- the undercarriage pieces other than the belly against the ground: the wheels and shells stand for the tracks;
- anything of one machine against anything of another, so machines in one scene never touch.

**Contact.** Every contact of the pieces and the load uses a time constant of two physics steps (10 ms) at critical damping, `solimp` (0.99, 0.999, 0.001), and a 5 mm margin, so resting parts float 5 mm above what they rest on.

**Integrator and friction cone.** The whole scene uses MuJoCo's semi-implicit Euler integrator and its elliptic friction cone with an impedance ratio of 10, for the tracks, the pieces, the load and the oil alike. The integrator is one field of the model's options (`mjModel.opt.integrator`), so it cannot differ between parts of a scene. With implicitfast in place of Euler, a machine parked on a 15° slope loses contacts: over 4 s they dip from 45 to 11, and 37 remain at the end, with the base moving vertically at up to 14.7 mm/s, where Euler keeps all 45 and the base still to 0.006 mm/s. On 10° both integrators keep all 45 contacts and the base still to 0.003 mm/s. The oil's spring is implicit under either integrator, because the hydraulics layer adds its stiffness times the step to the joint's armature for the step (see [Hydraulics model](hydraulics.md#hydraulics-model)). Euler adds no energy in the passive runs below.

**Friction.** Two coefficients are drawn per run, and each surface keeps its own:

- **The tracks against the ground:** one coefficient per ground, drawn from 0.55 to 0.58: the lateral resistance coefficient μt for steel tracks on hard ground in a tracked-vehicles lecture based on Wong ([lecture][umd]). Undrawn ground uses 0.565. `write_friction` puts it on the ground's shapes and on every track pair, along and across alike. The same lecture gives 0.87 to 1.11 for grass. The spec sheet's 35° gradeability needs at least 0.70, so it belongs to ground like the grass row, not to hard ground. At 0.565 the machine slides down slopes steeper than 29.5°, on flat ground and with a bump or kerb under a track alike, and drawn slopes stop at 20°.
- **The machine's steel pieces:** one coefficient per run, uniform in 0.30–0.70 (`draw_friction`, `set_friction`). Both ends come from secondary copies of published tables, unverified against the originals: steel sheet piling on clean sand and steel on steel at 0.30 ([NAVFAC values via GEO5][geo5], [a civil design friction table][cof]); dry concrete on rock at 0.60–0.70, standing in for steel on rock, for which no table was found ([the same civil table][cof]). [Misumi][misumi] gives 0.5–0.8 for dry steel on steel, inside the range.
- **The load:** its own draw, 0.45–0.70 (below).

The two do not mix. The track pairs set their own friction, so `set_friction` never reaches a track. The pieces and the load have a higher friction priority than the ground, so against the ground they use their own coefficient and the ground's draw does not reach them. Between the load and the machine's steel, MuJoCo uses the larger of the two.

**Friction cone.** MuJoCo's soft friction pushes a sliding contact out of the surface. The normal acceleration is about μ·b·v/(1+μ²), for slip speed v and friction damping b, so a track slipping fast lifts its side. A lower b lifts less, but the friction no longer reaches μ times the normal force while sliding, and the machine slides too far. Values of b from 5 to 100 were swept at impedance ratio 10. At b = 40 a machine sliding from full speed stops at 1.01 along and 0.99 across of the Coulomb distance v²/(2μg), and a track that keeps slipping lifts its side by about 1 mm: the turns below.

**Ground.** Each machine has its own ground of MuJoCo primitives, 27 by 27 m around its swing centre, carrying the scene's grid:

- a plane, tilted for a slope and set to a level;
- a pool of 8 boxes for steps, kerbs and the banks of ruts;
- 6 spheres buried so that their caps make bumps.

Unused boxes and spheres are parked under the plane. `draw_ground(seed)` draws one ground:

- a slope of up to 20° in any direction;
- 0 to 2 steps of 5 to 40 cm;
- 0 to 2 kerbs, 10 to 20 cm high and 0.2 to 0.4 m wide;
- 0 to 2 ruts, 5 to 15 cm deep and 0.3 to 0.6 m wide;
- 0 to 6 bumps of 3 to 15 cm, with radii of 0.3 to 1.5 m;
- a friction coefficient from 0.55 to 0.58.

The feature ranges are assumed for a 12 t machine on a site; none is sourced. Every feature lies in a field from 3 m behind to 10 m ahead of the swing centre and 6 m either side, inside the sun's shadow box, and the same seed gives the same ground. The bucket tip reaches 8.49 m from the swing axis and the hook 7.68 m. The farthest drawn block hangs at most 5.42 m beyond the hook (the leg plus the block's diagonal), so the ground has to reach 13.1 m at every swing angle; the half width is that, rounded up to 13.5 m. Machines in one scene stand side by side, 27 m apart across their tracks.

These functions place and track a machine on its ground. A refusal raises `ValueError` and leaves the model exactly as it was:

- `apply_ground` writes a ground into one machine's shapes and friction, and puts the machine's load at its home position resting on it. Ground that would leave the block against the machine or with ground between its spheres is refused.
- `settle` sets the machine down and steps it until it is still. A welded machine is put at its home height at the place instead, and refused when any of its contacts would lie deeper than the 5 mm contact margin, so a weld never holds a machine buried in raised ground. A free machine is set parallel to the plane and lifted until nothing of it lies below the ground, then dropped 1 cm. Over a bump or kerb on a slope near the friction angle that start fails: the machine starts balanced on the feature with wheels in the air, comes off it and slides. With the features of the slope check under **Checks** and the arm in the travel pose, at 0.97 of the friction angle it slid 6.3 m over the bumps along the slope, 10.9 m over them across the slope and 1.3 m over the kerb across the slope, and over the kerb along the slope it tipped over. A 1 mm drop does the same: 5.8, 4.8 and 1.4 m, and the kerb along the slope tipped over again. At 0.9 of the friction angle, with a 1 mm drop, it slid 2.2 m over the bumps along the slope and 0.36 m over the kerb across it, tipped over on the kerb along it, and came to rest over the bumps across it 0.13 m from its place and tilted 4.2° from the plane, which `settle` accepts. `settle` refuses the others and `stand` redraws; drawn slopes stop at 20°, 0.68 of the friction angle. On a plain slope at 0.97 the machine slides 6.6 cm after the 1 cm drop and 7 mm after a 1 mm drop before it rests (see *Sliding friction near the friction angle* under **Left out**). It steps a copy of the whole scene, because one constraint solve covers every machine, so one machine's reset costs a whole scene's steps: `stand` took 0.11 to 0.48 s for one machine alone and 0.51 to 1.95 s for one machine of eight, over three seeds. A separate one-machine model would be cheaper, but would need the drawn masses, ground and load copied into it.
- `stand(seed)` redraws the seed's ground, up to 20 times, until the ground is accepted and the machine comes to rest on it. A feature under the block's home position counts as refused ground, so the redraw biases where features land (see **Left out**).
- `Hydraulics.reset(..., ground=seed)` uses `stand`, then sets the joint loads and the sensor buffer from the settled state.
- `off_features` is true once a machine's base has left its 27 by 27 m ground. Past the edge the plane still carries it, with no features.

`apply_ground` moves shapes of the world body after the model is compiled. MuJoCo keeps the world body's bounding-volume tree from compile time, so the tree is rebuilt from the moved shapes on every write; otherwise MuJoCo's broad phase would miss contacts with moved shapes outside a pair. The same write marks the ground's shapes as not sharing a frame with their body, because `mj_setConst` would otherwise mark a plane at the origin as fixed to it and ignore its new position.

**The load.** `hma.machine.load` hangs a rigid precast concrete block by a four-leg sling from a lifting point on the back of the bucket. The density is 2,400 kg/m³, assumed for normal-weight concrete.

The rigging follows the Construction Plant-hire Association's guidance on excavators used as cranes ([CPA CIG 0801][cig]): the hooking device may sit on the dipper, the quick hitch or the bucket, and slings must hang free at all times.

- **Hook.** A site 0.42 m from the bucket pin, 2 cm outside the back of the bucket.
- **Lifting gear assumed.** A four-leg grade 80 chain sling, 10 mm chain, on four cast-in lifting anchors, one at each top corner of the block. By the uniform method for grade 80 slings, one 10 mm leg is rated 3.15 t, and a three- or four-leg sling 6.70 t at up to 45° from vertical ([Steel & Tube chart][wll], for slings made to AS 3775.2 or equivalent standards). The chart rates three- and four-leg slings the same, allowing for legs that do not share the load equally. 10 mm is the smallest chain whose four-leg rating covers the 5.06 t top of the mass range below. The design factor is 4: chain is rated at a mean stress of 200 N/mm² and must not break below 800 N/mm² ([S3i][s3i-chain], for grade 80 and grade 100; read from a supplier, not from EN 818-4 itself, so unverified against the standard). The anchors are not sized. Lifting anchors for precast concrete are rated under [VDI/BV-BS 6205][vdi6205]; manufacturers' manuals quote factors of 3 against steel failure and 2.5 against concrete failure from it (unverified: the guideline itself was not read).
- **Readings against the rating.** `leg_tensions` gives each leg's tension and `hook_force` the force on the hook, in newtons. `LEG_WLL` (3.15 t, 30.9 kN) and `SLING_WLL` (6.70 t, 65.7 kN) are the thresholds to compare them against. Nothing acts on them: a reading over the rating changes nothing in the simulation. A 5,000 kg block hanging still reads 14.2 kN per leg and 49.1 kN on the hook. The same block, given 3 m/s downward, peaks at 130.5 kN in one leg (4.2 times its rating, above the 124 kN breaking force) and 386 kN on the hook. The peak is set by how soft MuJoCo makes the legs' length limit, not by the stretch of real chain, so it is not a prediction of a real snatch load.
- **Master link.** A 2.2 kg point mass joins the four legs. The mass is that of a grade 80, 8 mm four-leg master link assembly rated 4.25 t ([S3i][s3i]; [Thiele][thiele] lists 2.29 kg for the same size). The link for a 10 mm sling would be heavier; the mass is assumed, and small against the load.
- **Attachment.** The master link hangs from the hook as an ideal swivel: a point that turns freely about every axis, without friction. This is a chosen attachment, not a property of a master link on a bucket hook. Left out: the headroom the hook and link take below the bucket, the link binding in the hook, and any resistance to twisting.
- **Legs.** Each is a tension-only tendon from the master link to one top corner of the block. The legs meet the master link at its point, so the block turns freely about the hook.
- **Hooked or not.** Two connect constraints hold the master link either to the hook or to the middle of the block's top face. Which one is on is part of the simulation state (`MjData.eq_active`), so it resets with the scene, saves and restores with `mj_getState` and `mj_setState` when the state flags include `mjSTATE_EQ_ACTIVE` (as `mjSTATE_INTEGRATION` and `mjSTATE_USER` do; `mjSTATE_PHYSICS` does not), and differs between two `MjData` on one model.
- **Hanging free.** The legs clear the bucket only once it is curled far enough. `hook_load` and `hang_load` refuse a pose where a straight leg would pass through any link's mesh. After hooking, a leg can still pass through the bucket if the bucket uncurls; nothing stops that.

One seed draws one load (`draw_load`). The mass, the block's proportions and the leg angle are drawn together, so every load drawn can be lifted 0.3 m clear of the ground within the chart:

| Drawn | Range | Basis |
|---|---|---|
| Mass | 200–5,060 kg | The [ZX120 lift chart][zx120]'s over-side ratings at the bucket pin, less the 400 kg bucket, at the pin heights where a block can hang 0.3 m clear below the hook: 2,950 kg at 4.5 m, 5,060 kg at 3.0 m and 4,980 kg at 1.5 m. The over-front ratings are higher. A drawn mass never exceeds the rating at a height where the drawn block and legs fit below the hook. The hook sits 0.42 m from the pin, so the true rated load differs a little with pose |
| Length, height | 1.0–2.0 and 0.5–1.0 times the width | Assumed |
| Centre of mass | Up to ±5% of each side from the centre | Assumed |
| Sling leg angle | 15–45° from vertical | Assumed; 45° is a common limit for multi-leg slings (unverified) |
| Concrete friction | 0.45–0.70 | Concrete on steel 0.45 to concrete on dry rock 0.60–0.70, in [the same civil table][cof] (unverified) |

Over 2,000 seeds the drawn mass runs from 201 to 5,048 kg, with a median of 1,758 kg.

The functions that move the load. A refusal raises `ValueError` and leaves the model and data exactly as they were:

- `apply_load` sets a drawn load on the model. It refuses a side shorter than 0.1 m, the diameter of the contact spheres, and an inertia about the centre of mass that is not physical.
- `place_load` sets the block at rest on the ground under a point. The block takes the slope under it: it is set on the lowest plane that lies on or above the ground under every bottom sphere, so at least three spheres carry it. Those start 1 µm inside the contact margin, so the block starts at rest instead of falling onto its contacts. It refuses while the sling is hooked, off this machine's ground, against the machine, and where ground pokes up between the spheres.
- A reset puts the block at its home position on the ground, 7 m ahead of the swing centre. `apply_ground` and `apply_load` apply the same check as `place_load` there, before anything is written: ground or a load that would leave the block against the machine or with ground between its spheres is refused, the model is left as it was, and the caller can draw again.
- `hook_load` attaches the sling. It refuses when already hooked, when the hook is not above the block's top face, out of reach of the legs, or where a leg would pass through the machine.
- `unhook_load` refuses unless the block is resting: its ground contacts carry at least 95% of its weight, and it moves at under 0.01 m/s and 0.01 rad/s. Both thresholds are acceptance choices.
- `hang_load` starts a run with the block hanging at the full drop below the hook. It refuses a start where the block would touch the machine or come within the contact margin of the ground, or where a leg would pass through the machine.

The friction and load draws are separate functions keyed by seed. A run's reset does not call them yet, because no episode loop exists.

**Checks.** Each check in `tests/test_machine_ground.py` reproduces a hand figure or a stated limit:

| Check | Result |
|---|---|
| Energy in passive runs: sideways into a 0.2 m kerb and a 0.38 m step at 1 m/s, sliding along, landing from 5 cm moving sideways at 0.2 m/s, counter-rotating beside a 0.4 m step, sliding down a slope at 0.9 of the friction angle | Never rises over 3 s (test: under 1 J); no velocity reversal on landing |
| Stop distance from 1.53 m/s against v²/(2μg), sliding | 1.015 along, 0.991 across (test: within 3%) |
| Braking from full speed on flat | 1.008 of the same distance (test: within 5%) |
| Tipping load against hand statics, front, rear and side, flat and on 10° slopes | Within 0.2% (test: 0.995 holds, 1.005 tips) |
| Edge across the tracks under a wheel, and an edge along between the rails | The tipping line moves to the edge (test: 0.98 holds, 1.02 tips) |
| Edge across the tracks at 1.20 m, between a wheel and the last belt roller, the worst place in the table under **Left out** | Holds 0.85 of the hand load about the edge, tips at 0.87 |
| Propped on the bucket, tracks pitched 25°, steel friction 0.30 and 0.70 | Brake load at most 3.8 kN of the 51 kN brake cap (test: under a tenth); drift 0.015 mm in 4 s |
| Full speed into a wall, front held by the oil and the swing brake, over 8 s | Moves 1.6 mm over 3 s. Every track contact on the ground slides at its friction limit: summed friction over μ times summed normal force 0.981 (test: within 3%). The wall's normal force balances the ground's net friction along the travel direction: 0.998 (test: within 1%) |
| Parked and pushed sideways into a wall with 120 kN | No overlap with the wall |
| Driving onto a 0.1 m step at 0.25 to 1.53 m/s, 6 and 10 m deep, arm in home pose | Climbs it, and with the arm in the travel pose too; at 0.25 and 0.5 m/s peak pitch 4.00° and 4.01° against 3.91° from the geometry (test: within 5%) |
| Driving onto a 0.2 m step at 0.25 m/s | Climbs it; with the belt rollers frictionless it stalls on the edge ([issue 58](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/58)) |
| Full speed up a 20° slope | 1.1299 m/s against 1.1301 m/s from the power limit |
| Full speed down 15° and 20° slopes, then the brake | Holds 1.528 m/s; stops in 0.41 and 0.66 m |
| A track in the air, the other loaded at 0.98 of its cap | Both keep their commanded speeds; the loaded track gets its full force |
| Positive drive power under random commands on drawn ground | Peaks between 0.99 and 1.00 of the 45.5 kW share |
| Pivot turn, counter-rotation, a gentle curve | Turns, at 16% to 37% of an even-pressure hand figure on flat ground and 5% to 10% on a 10° slope; the hop stays under 2 mm ([issue 57](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/57)) |
| Parked at 0.9 of the friction angle | 0.16 mm in 4 s |
| Parked with a 0.12 m bump under each track, or a 0.15 m kerb across both, midway between two wheels; set down on 10° and the slope turned to the angle over 6 s, along and across | At 0.97 of the friction angle moves under 0.2 mm in 2 s, with none of the normal force on the frictionless shells. While the slope turns it moves under 0.2 mm, except over the kerb along the slope, where it slips 17.9 mm once, between 0.85 and 0.9 of the friction angle, and then holds (test: under 2 mm while the slope turns, 25 mm for that case, and 1 mm in the 2 s after); at 1.03 slides 0.56 to 1.29 m in 2 s, as on flat ground |
| A welded machine set at home height into drawn ground that would bury it (seeds 12, 7, 11) | Refused; the reset redraws until no contact is deeper than the 5 mm margin |
| High-centred on a 0.3 m pad | Sits still |
| A block dragged at 0.23 to 1.38 m/s with the ground's contact settings | Reads μ within 3% |
| 300 resets on drawn ground at random headings | At rest, no exception, first load readings equal to the steady ones |
| Integration state saved and restored; rollouts sharing one model, stepped in turn | Repeat bit for bit into the same and a fresh MjData |
| Two machines in one scene for 20 s, one driven at random | The other moves by 3.5e-18 m |

**Wall.** Driven at full speed into a wall, the machine bounces on and off it: its front wheels and shells touch the wall on about two steps in five, and the summed drive force swings by a fifth of its mean from step to step. The test therefore averages over 8 s and checks the contact forces against their own hand figures. The belts slip at 0.79 and 0.73 m/s while the machine stands, so every track contact on the ground should slide at its friction limit: the median contact sits at 1.000 of μ times its normal force, and the summed friction is 0.981 of μ times the summed normal force, the rest being contacts that land or lift within the step. With the machine still, the wall's normal force must balance the ground's net friction along the travel direction: it does to 0.998. The ground carries 0.88 of the machine's weight and the wall 0.12, through the friction of the front wheels turning against its face, and the ground's friction does not all point along the travel direction, so its net along it is 0.884 of μ times the ground's normal force. The check used to compare the push with μ times the whole weight, which has no hand derivation once the wall carries weight, and read 0.996 ([issue 69](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/69)).

A further test breaks the physics on purpose and checks that each break fails its check: doubled friction, end wheels removed, wheel coupling removed, brakes released, power limit removed, the tipping line moved 5 cm, belt rollers without friction (the machine slides off a kerb on a slope below the friction angle, and stalls on a 0.2 m step), belt rollers spinning free of the drive (while the slope turns to 0.97 of the friction angle the machine slips 0.22 m over a kerb along the slope and 5 mm over bumps across it, and afterwards slides 0.23 m off a kerb across it; over bumps along the slope the bumps' shape holds it, with roller friction or without), and the friction damping set to 20 s⁻¹ (the tracks at a wall no longer slide at their friction limit) or 100 s⁻¹ (the slipping tracks of a pivot turn hop past the test's bounds: the base moves by 2.3 mm and 44% of steps lose every contact). In the tipping checks the joints are held at a friction of 1e9 N·m, so those results do not depend on the joint force limits. The pin sits 1.5 m above the ground, where the bucket clears it. `python -m hma.machine.measure` prints:

| Load at the bucket pin that tips the machine, with bucket | Hand statics, kg | Simulated, kg | Difference |
|---|---|---|---|
| Over the front, flat, 6.0 m out | 3,413 | 3,418 | +0.2% |
| Over the rear, flat, 4.5 m out | 5,356 | 5,364 | +0.2% |
| Over the side, flat, 4.5 m out | 3,528 | 3,533 | +0.2% |
| Over the front, 10° nose down, 6.0 m out | 2,640 | 2,644 | +0.2% |
| Over the side, 10° cross slope, 4.5 m out | 2,494 | 2,498 | +0.2% |

The search stops within 0.5% of the hand figure, so +0.2% is within its resolution.

Against the [spec sheet][zx120]'s lift chart, the table gives 75% of the model's tipping load at every rating the chart marks as limited by tipping. It comes from `python -m hma.machine.statics`: no bucket, load at the bucket pin, kg.

| Height, radius (m) | Front: model / chart | Diff | Side: model / chart | Diff |
|---|---|---|---|---|
| 4.5, 6.0 | 3,086 / 3,040 | +1.5% | 2,155 / 2,110 | +2.1% |
| 3.0, 4.5 | | | 3,247 / 3,200 | +1.5% |
| 3.0, 6.0 | 3,014 / 2,980 | +1.1% | 2,089 / 2,050 | +1.9% |
| 1.5, 3.0 | | | 5,322 / 5,380 | −1.1% |
| 1.5, 4.5 | 4,474 / 4,470 | +0.1% | 2,985 / 2,980 | +0.2% |
| 1.5, 6.0 | 2,899 / 2,880 | +0.7% | 1,982 / 1,960 | +1.1% |
| 0.0, 3.0 | | | 4,954 / 5,070 | −2.3% |
| 0.0, 4.5 | 4,253 / 4,280 | −0.6% | 2,789 / 2,810 | −0.7% |
| 0.0, 6.0 | 2,799 / 2,790 | +0.3% | 1,891 / 1,880 | +0.6% |
| −1.5, 3.0 | 8,275 / 8,440 | −2.0% | 4,896 / 5,030 | −2.7% |
| −1.5, 4.5 | 4,162 / 4,200 | −0.9% | 2,707 / 2,740 | −1.2% |
| −1.5, 6.0 | 2,759 / 2,760 | 0.0% | 1,853 / 1,850 | +0.2% |
| −3.0, 3.0 | | | 4,990 / 5,120 | −2.5% |
| −3.0, 4.5 | 4,199 / 4,240 | −1.0% | 2,741 / 2,780 | −1.4% |

Every entry is within 2.7%. With the earlier mass split and sphere contacts, the model was 16 to 23% above the chart over the front and 24 to 31% over the side. The chart's hydraulically limited ratings, and how hard the boom can press down, do depend on the joint force limits, which are still constant caps.

**Checks against hand calculations** (`tests/test_machine_contact.py`). The drag rows are within 10%, with the swing torque reading 4.1% low. The others are within 1%, and the tests hold them to that, the pressed bucket to 0.5%:

| Check | Simulated | By hand |
|---|---|---|
| Bucket pressed on the ground, boom at main relief, no friction: ground reaction | 50,935 N | 50,906 N, from moments about the boom pivot with the boom torque from its chamber pressures less its seals' full sliding drag. With the seals taken out of the oil model it reads 51,416 N, 1.0% over this hand figure, which the 0.5% bound catches |
| Machine propped on its bucket: bucket reaction | 29,135 N | 29,133 N, from moments about the track contact centre |
| Same machine: bucket plus tracks | 117,720 N | 117,720 N, the machine's weight |
| Bucket dragged by the swing at 0.02 rad/s, friction 0.4: normal force | 7,971 N | 8,000 N, the force the boom torque is set to press with |
| Same drag: friction force | 3,188 N | 3,200 N (0.4 × normal force) |
| Same drag: swing torque | 14,263 N·m | 14,871 N·m |
| Same drag on flat ground: friction over normal force | 0.400 | 0.4 |
| Same drag on 10° sloped ground: friction over normal force | 0.400 | 0.4 |
| 2,000 kg block swinging on its sling: period | 2.715 s | 2.705 s, compound pendulum |
| 3,000 kg block hanging: sling tension | 33,978 N | 33,983 N (mg / cos 30°) |
| Same block: boom, arm and bucket joint loads | 183.9, 78.0, 5.5 kN·m | 184.1, 77.9, 5.5 kN·m |
| 2,000 kg block lifted 1.71 m: sling tension, mean over 3 s | 22,575 N | 22,655 N |

The pressing, propping, pendulum and lift rows run through the oil model. The first row checks the contact against the oil: pushing the boom down works the rod side of its cylinders, and at main relief they give 174.6 kN·m at this boom angle (−24.5°), inside the 163 to 187 kN·m the cylinder table gives near it (see [Cylinders](#cylinders)).

The drag rows and the 3,000 kg block hold the joints with stiff speed servos in place of the oil. Each held joint gets a joint damping of 1e8 N·m·s/rad and a control of 1e8 times its set speed, so it pushes with 1e8 times the difference between the set speed and its own. The implicit part of MuJoCo's Euler integrator includes only the derivatives of joint damping ([MuJoCo integrators][mj-integrators]), so a servo this stiff is stable at the 5 ms step as joint damping; written as an actuator's velocity bias it would be integrated explicitly.

A drag needs a set pressing force and a steady slow swing speed, and the oil gives neither. With the boom lowered at 0.3 of full command onto flat ground, 0.4 of full swing command does not move the bucket, held by the open-centre dead zone, and full command swings it at 0.13 rad/s on average with a standard deviation of 0.03 rad/s, six times the 0.02 rad/s the check uses.

A hung block needs a front that comes to rest. The tests put the joints on the oil with the block unhooked, with the boom's head pressure set for the machine alone (6.9 MPa), and then hang the block at once, so the boom drops until its oil holds the block. Holding the 3,000 kg block at this pose needs 29.6 MPa in the boom head; the drop overshoots it, the boom head peaks at 38.1 MPa, through its 37.3 MPa overload relief, and the boom ends 0.114 rad lower after 3 s. From 1 to 3 s the sling swings between 0.74 and 1.23 times its static tension. The boom's seals then damp the bounce (see [Hydraulics model](hydraulics.md#hydraulics-model)), and from 6 s after it is hung its tension reads within 1% of statics at each of five instants a second apart, at 0.997 to 1.009 of it (`test_hung_load_on_the_oil_reads_its_sling_tension_on_the_instant`). The joint loads stay on servos because the block's pendulum sway, which nothing damps, tilts the hook force. In the full lift below the tension still swings once the boom stops, so it is checked as a 3 s mean. The 5,000 kg block in the sling check needs 44.7 MPa, more than the overload relief holds, so on the oil the boom sinks through the relief (the head peaks at 38.9 MPa) by 0.134 rad in 3 s, and two of the four legs go slack. The hooked-state check holds the joints rigidly too, because the oil's state is held in the hydraulics layer, not in MuJoCo's state.

What the table establishes: the statics, drag and pendulum rows show that the simulation solves the idealised equations the hand calculations use. They do not validate contact compliance, snatch forces, how the attachment articulates or how fast a swinging load's sway dies away against a real machine. The contact settings (stiffness and damping, impedance, margin and the 5 ms step) still need a check of their sensitivity to the timestep and to each parameter.

Dragged on the primitive ground, the bucket reads friction over normal force of 0.400 at every swing speed from 0.02 to 0.3 rad/s (tip speeds of 0.09 to 1.4 m/s) on flat ground, and 0.392 to 0.400 on a 10° slope, with no force arriving through tilted contacts. On the earlier height-field ground the teeth caught on its grid: 0.411 at the slowest and 0.549 at the fastest, with the bucket hopping.

Other checks in the same file and in `tests/test_machine_load.py`:

- **Driven parts stop at what they hit.** Every joint, swing included, was driven end to end at full command through the oil from five swing angles. The deepest overlap was 8.3 mm, against 19.5 to 20.1 mm allowed for the fastest tip speed in each run (5.29 to 5.46 m/s; see **Impact** below). Driven down at full boom command, the bucket does not overlap the ground at 5.15 m/s, against 18.9 mm allowed. Collisions not driven in these runs, such as the load against the boom, are not tested this way.
- **Parts rest where they land.**
  - The bucket, arm and boom each come to rest on raised ground, pushed down at main relief, and stay in contact on every step.
  - A ridge higher than the ground clearance carries the whole machine on its belly, its full weight.
  - The counterweight stops against a mound beside the tracks at 25.2° of swing.
  - A bucket swung over the track corner stops on it, with the arm at main relief.
- **No energy is gained, up to 6 m/s.**
  - A 3,000 kg block landing at 5.5 m/s, level and tilted 0.1 and 0.3 rad, at six points within one step's travel, never gains more energy than its contacts can hold, and comes to rest. The bound is the weight of the block and master link times the deeper of the contact's 1 mm impedance width and the block's deepest compression below its rest height. Level, it comes to rest flat, within 0.01 mm of its half height plus the margin.
  - On the earlier height-field ground, landings were scanned at 16 points within one step's travel and tilts up to 0.6 rad. They stayed clean up to 6.0 m/s. From 6.5 m/s one to three landings in 16 gained 16 kJ or more, and dropped from 8 m the block ended under the ground ([issue 52](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/52)). That scan has not been repeated on the primitive ground. The bucket tip's fastest speed in the end-to-end runs above is 5.5 m/s. `unhook_load` refuses a block in the air, so no block is let fall. A hooked block moving with the hook, or swinging on its sling, can strike the ground; how fast has not been measured.
  - Pressed at 20 times its weight, the same block sinks 0.02 mm. Released, it does not bounce, and it creeps less than 0.001 mm in 10 s.
- **A full lift works** through the oil, on a welded and on a free base. A 2,000 kg block is lifted 1.71 m at 0.7 of full raise command, swung 72° (the lever released after 2 s), carried 6.5 m, set down until the sling is slack, unhooked and left still, within 0.01 mm of its rest height. Lifting a block whose sling is slack snatches it: at 0.7 of full command the sling peaks at 3.1 times its static tension on a welded base and 3.2 times on a free one, at full command 7.0 and 9.5 times.
- **The load starts at rest.** Placed, reset, reset onto newly written ground or placed on a 10° slope, it sags less than 0.2 mm and moves at under 1 mm/s over the first second. On the slope it rests tilted with the ground. Reset onto uneven ground (two buried spheres either side of its home on ground tilted across, so that it rests in the valley between them), it settles by under 1 mm onto its supporting spheres and is still at the end. Ground with a ridge under the block's home position, and a load too long to rest beside the bucket there, are refused and change nothing.
- **Hooked state is simulation state.** A reset, through the hydraulics layer or the home keyframe, returns an unhooked block at rest on the ground with no applied force. Two `MjData` on one model keep their own hooked state, and `mj_getState` and `mj_setState` with `mjSTATE_INTEGRATION` carry it (with the joints held rigidly, since the oil's state is not part of MuJoCo's).
- **Every draw can be lifted.** For 2,000 seeds, the formula that bounds the draw finds a chart height where the drawn block hangs 0.3 m clear below the hook within the over-side rating less the bucket. That checks the formula against itself; the lift is checked in the simulation for the two heaviest and the two tallest of those draws. Each is placed, hooked at its chart row's radius, and lifted through the oil at full raise command on a free base until it is more than 0.3 m clear, with the bucket pin within the chart point and the machine tilting by under 0.5°. With the lever released the block bounces on the oil and the free machine rocks: one second after the release the sling tension still swings by about a fifth of its static value, and its 1 s means move by about 2% from one second to the next, more on the two tall lifts at 4.5 m out, where the machine rocks the most. The test lets it settle for 4 s and asks for the mean tension over the next second to be its static value to within 2%: it reads 0.3%, 0.3%, 0.3% and 0.1% high. It used to read the second straight after the release, where this machine read 0.6%, 1.3%, 2.4% and 2.3% low and the source model's split, on a heavier lower frame, 0.9%, 1.6%, 0.6% and 0.8% low.
- **Runs repeat.** The same seeds repeat a contact-rich run bit for bit.
- **Machines stay independent.** In a two-machine scene, one machine lifts a block through the oil while its neighbour presses its bucket on the ground. On a welded and on a free base, the lifting machine follows the same path as it does alone, to within 1e-6.

**Speed.** `python -m hma.machine.throughput --before <src directory>` runs each scene three times for 20 simulated seconds after 4 s of warm-up, alternating each run with the same run on the other tree. Physics steps per second through the hydraulics layer, the nominal machine on a free base:

- **Standing:** random swing commands at 10 Hz, with the arm in the air.
- **Working:** random commands to all four joints at 10 Hz.
- **Propping:** the boom pushed down at 0.6 of full command onto level ground, which lifts the tracks.
- **Carrying:** a 2,000 kg block hanging, with random swing commands.
- **Travelling:** random travel and joint commands, with the block set aside.

Against the same step as NumPy code, before it was compiled ([issue 50](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/50)):

| Scene | Now | Before | Now / before, median (range) | Contacts now |
|---|---|---|---|---|
| 1 machine standing | 1,926–2,580 | 548–613 | 4.07 (3.51–4.21) | 45 |
| 1 machine working | 1,716–2,059 | 395–491 | 3.95 (3.61–5.21) | 45 |
| 1 machine propping | 1,642–2,721 | 570–644 | 4.23 (2.55–4.77) | 14 |
| 1 machine carrying | 2,448–2,583 | 571–641 | 4.03 (3.98–4.29) | 32 |
| 1 machine travelling | 1,438–1,813 | 429–552 | 3.14 (2.64–4.23) | 9 |
| 8 machines standing | 488–559 | 238–371 | 1.74 (1.51–2.05) | 360 |
| 8 machines working | 178–216 | 97–122 | 1.84 (1.46–1.85) | 360 |
| 8 machines propping | 497–522 | 249–305 | 1.81 (1.63–2.07) | 112 |
| 8 machines carrying | 571–654 | 281–306 | 2.17 (1.87–2.33) | 266 |
| 8 machines travelling | 188–554 | 82–316 | 1.79 (0.80–2.29) | 279 |

The processor is an Intel Core i7-1185G7 laptop chip (4 cores, 8 threads). Other jobs ran throughout. The processor load, sampled every 15 s and including the measurement itself, averaged 73% (42 to 100%), so single runs vary by up to a half and the absolute rates are only a guide; the ratios come from alternating runs, and the one ratio below 1 (eight machines travelling) comes from a single pair of runs during a load swing. Compiling the step made it 3.1 to 4.2 times as fast with one machine and 1.7 to 2.2 times with eight (medians). Timed around each call over 10 s of the working and travelling scenes, outside any profiler, MuJoCo's own step now takes 52% to 54% of the layer's step with one machine and 79% to 81% with eight, and retakes add 1% to 5% and 4% to 30% more MuJoCo steps. The track drive's Python takes 2% to 6% and seal friction 1% to 4%; the compiled loops and the Python around them take the rest, 36% to 39% with one machine and 16% to 18% with eight. Passing the layer's arrays to the compiled code costs 15 to 20 µs for each call that takes the full set, and a step makes three of those plus two per retake; the smaller compiled calls (valve openings, seal friction, the track drive's cap) cost a few µs each. Before the step was compiled, the oil model cost 3.2 to 4.2 times the speed valves with one machine and 1.8 to 3.6 times with eight, and MuJoCo's step took 15% of the time with one machine and 40% with eight under `cProfile`.

**Compiled against NumPy.** `tests/numpy_step.py` keeps the step as it was before it was compiled, and runs side by side with it for 60 decisions (1,200 steps) of random commands. On two stiffest corners and the nominal machine, welded in a pit, with full commands, the two stay within 6.7e-16 in every position and 1.8e-7 Pa in every pressure, with the same 89 retakes. On three drawn machines driving over the ground with random travel and joint commands, the two take the same 174 retakes, cap the same step and bound the check passes on the same step, and stay within 5.0e-9 in every position. Their pressures part by 2.0e4 Pa on the first step and come back within 1.3 Pa after one decision and 0.018 Pa after 30. On that first step both swing-motor ports and the unloaded side of each cylinder start at exactly tank pressure, so the pressure difference across a swing port's make-up check comes out at rounding level: 5.2e-12 Pa on the NumPy path, which opens the check at a conductance of 2e-23 that the step's later passes keep, and not above zero on the compiled path, which opens the check at its full conductance once the real 2e4 Pa difference arrives. A check opened at a rounding-level difference staying almost shut for that step is a weakness of the model, on either path ([issue 74](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/74)). The two paths solve the network in a different order of floating-point operations (NumPy's batched linear algebra against one machine at a time), so last-bit differences are expected; the valve openings, seal friction and the track drive's power cap match the NumPy code bit for bit. Runs of the compiled step repeat bit for bit between processes, whether they compile the step or load it from the cache.

**Left out**, with what each would change ([issue 29](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/29)):

- **Edges between wheels.** The machine stands on its wheel bottoms, 0.36 m apart, and on the belt rollers midway between them. A roller's round bottom rises 5 mm within 6 cm of its lowest point, so an edge that falls between a wheel and a roller does not meet the track until the machine has pitched over it: loaded at 0.88 of the hand figure about an edge at 1.20 m, the machine pitched 7.5° in 3 s, and at 0.92 it tipped over onto the drop. With the front of the tracks over a 1 m drop, tipping load as a share of the hand figure about the edge (tipped: pitched more than 0.5° in 3 s):

| Edge ahead of the swing axis, m | 1.08 | 1.14 | 1.20 | 1.26 | 1.32 | 1.38 | 1.44 |
|---|---|---|---|---|---|---|---|
| Tipping load / hand figure about the edge | 1.00 | 0.93 | 0.86 | 0.97 | 0.91 | 0.86 | 1.00 |

  Between a wheel and a belt roller the machine tips at up to 14% less than about the edge itself, where a real track's links carry the load out to the edge ([issue 6](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/6)). The frictionless support box the rollers replaced was flat, and tipped at 0.95 to 1.00 at the same edges. Two or three rollers per gap raise the worst of these edges only to 0.92 and 0.93.
- **Turning.** Skid-steer turns run at 16% to 37% of the rate a sliding-friction hand calculation gives with even track pressure on flat ground, and at 5% to 10% on a 10° slope with the weight along the slope included (the hand figures of [issue 57](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/57)). A 10° slope slows a gentle curve to under a tenth of its rate on flat ground. The sliding tracks hop: on flat ground they lose every contact on up to a third of steps, the base moves by up to 1.4 mm and accelerates vertically at up to 8 m/s². The friction cone above causes it ([issue 57](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/57)). The rates depend on how the load spreads over the wheels. With MuJoCo's uneven estimate of each wheel's contact stiffness in place of the even one (see **Tracks**), the pivot, the counter-rotations at a third and at full speed and the curve turn at 6.14, 5.67, 4.99 and 1.46 °/s on flat ground, against 6.11, 6.04, 4.87 and 1.73 °/s, and at 1.20, 1.39, 1.77 and 0.32 °/s on the slope, against 1.29, 1.41, 2.28 and 0.15 °/s; the hop's base travel changes by at most 0.31 mm.
- **Steps.** The tracks climb a 0.1 m step at any speed. At crawl speed (0.25 m/s) they climb 0.15 and 0.18 m steps square-on and at up to 30° to the edge, and 0.2 m at up to 15°, but not 0.22 m, which only a full-speed run at 15° to the edge climbs, or 0.25 m at any speed: the idler is a ground-level wheel on a rigid frame ([issue 58](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/58)). With the frictionless support box the belt rollers replaced, a crawling machine climbed nothing above 0.1 m.
- **Track flex, recoil springs and sag.** The wheels and belt rollers are hinged to a rigid frame with no suspension, and the belt between them is their round bottoms, with the frame shell 6 cm up. A bump narrower than their spacing rises between a wheel and a roller, by up to 12 mm, until it meets one of them; the belt does not wrap over it.
- **Rolling resistance.** None is modelled: on flat ground a track rolls with no drive force.
- **Brake creep.** The parking brake holds through a soft constraint, so a parked machine creeps by about 0.16 mm in 4 s at 0.9 of the friction angle. A spring-set brake holds still.
- **Sliding friction near the friction angle.** A machine started sliding at 0.5 m/s down a plain slope is slowed less than Coulomb friction gives. At 0.97 of the friction angle it slides 4.41 m and speeds up from 0.48 to 0.81 m/s over 8 s, where Coulomb friction stops it in 0.72 m; at 0.95 it slides 2.97 m against 0.43 m; at 0.9 it matches, 0.219 against 0.216 m. The effective sliding friction near the friction angle is about 5% below the set coefficient, and the cause is not known ([issue 71](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/71)).
- **Travel hydraulics.** The power limit is a fixed 45.5 kW and the stall force a fixed 102 kN. There is no travel circuit, crossover relief or two-speed shift. The tracks draw on the engine apart from the pumps: their 45.5 kW at the belts and the pumps' 55.25 kW of oil power are each the whole 65 kW of engine power after its losses, so travelling at full power while the arm works at full power needs 130 kW of engine power, twice the engine's 65 kW, where a real machine shares one engine between both.
- **The ground's edge.** Features lie within each machine's 27 by 27 m, but its plane collides without end, so a machine that drives past the edge carries on along the same grade: moved 20 m out on flat ground it stood on all 45 contacts. `off_features` reports when the base has left that area. The drawn plane stops at the edge, so on sloped ground the level surround meets it at a step with a gap below ([issue 59](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/59)).
- **Where features are drawn.** The block's home is 7 m ahead of the swing centre, and ground with a feature under it is refused: 48 of the first draws for 200 seeds were refused and redrawn. Drawn features therefore sit under the block's home less often than elsewhere.
- **Cylinders and bucket linkage.** They have no collision shape, so they pass through the ground and the load. They stand 18 to 41 cm outside the link pieces. Shapes for them would need bodies moved by the joint angles, which in MuJoCo means closed kinematic loops ([issue 41](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/41)).
- **Uncovered parts of the upper structure.** Handrails, mirrors and the engine hood above 1.0 m have no collision shape: up to 66.6 cm of mesh lies outside every hull. The load hangs in front of the upper structure and cannot reach them. The ground reaches them only after the machine has rolled past its counterweight. A hood shape within 10 cm of the mesh would need 19 pieces ([issue 35](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/35)).
- **Tail swing.** The upper structure's mesh reaches 2.50 m from the swing centre at its rear corners; the [ZX120 spec sheet][zx120] gives 2.13 m. Collision follows the mesh, so a swung counterweight meets an obstacle up to 0.37 m early. The difference is in the source mesh, not in the conversion. The sheet gives the same 2,130 mm for both the rear-end swing radius and the rear-end length, so the real counterweight's back is an arc about the swing centre. The source mesh has a flat back 2.21 m behind the swing axis, with square corners 1.20 m either side of it. In the source file the swing axis passes through the centre of the swing bearing, the units are metres and no transform is applied.
- **Sliding contact hop.** A contact that slides under load lifts off and lands again, many times a second. In MuJoCo's soft contact, "the only way to initiate slip is to generate some motion in the normal direction"; the documentation calls such effects "numerically small yet undesirable", and contact without softness "is not allowed in MuJoCo" ([Physical realism and soft contacts][mjsoft]). Propping with the boom alone, from the pose under *Propping*, the bucket tip slides towards the machine as it tilts back and hops. Measured with seal friction on the nominal machine, over the span in which the tip slides:

  | | 0.6 of full command | Full command |
  |---|---|---|
  | Span | 2–8 s | 1–3.3 s |
  | Bucket in contact, share of steps | 0.69 | 0.28 |
  | Tip sliding speed | 132 mm/s | 653 mm/s |
  | Tip travel over the span | 0.79 m | 1.50 m |
  | Tilt at the end of the span | 24.6° | 44.8° |
  | Tip height within each 0.1 s, detrended: RMS; median and worst peak to peak | 0.46; 1.31, 1.47 mm | 0.74; 2.02, 4.39 mm |
  | Bucket reaction ÷ hand statics, 0.1 s means | 0.95–1.06 | 0.88–1.19 |
  | Bucket reaction ÷ hand statics, 0.5 s means, wherever the windows start | 0.99–1.02 | 0.98–1.10 |
  | Highest one-step reaction ÷ mean | 2.2 | 5.0 |
  | Pump pressure, highest | 18.8 MPa | 27.6 MPa |

  The hop averages out only in part: over 0.5 s the bucket reaction is within 2% of statics at 0.6 of full command, but at full command within 10%, and how close depends on where the 0.5 s windows start, since a window that ends just after a landing carries its spike. No relief opens while the tip slides. On the earlier height-field ground the hop's size depended on the step, the friction and the sliding speed, and none of the settings tried removed it while the tip slid ([issue 42](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/42)); that has not been repeated on this ground. When the tip does not slide there is no hop: letting the arm out as the boom pushes (*Propping*) keeps the bucket in contact on every step, with its reaction within 0.3% of statics.

  **Readings.** `observe()` returns each reading as it stands on one physics step. The controller's readings are to be the mean over each control period instead, because a single step lands at an arbitrary point of the hop and carries its full swing. From one 0.1 s period to the next, while the tip slides at 0.6 of full command over 2–8 s, the RMS ripple (each period's value minus the average of its two neighbours) is, for period means and for single-step snapshots taken at each period's last step:

  | Reading | Period mean, RMS (worst) | Snapshot, RMS (worst) |
  |---|---|---|
  | Six cylinder chamber pressures | 0.01–0.05 MPa (0.25 MPa) | 0.03–0.48 MPa (0.88 MPa) |
  | Base pitch rate | 0.013 °/s | 0.039 °/s |
  | Base vertical specific force | 0.018 m/s² | 0.29 m/s² |
  | Base pitch | 0.0012° | 0.0013° |

  At full command the snapshots are worse still: up to 1.36 MPa at worst and 0.63 m/s² RMS, against 1.06 MPa and 0.06 m/s² for the period means. With the tip held, from 1.5 s until it starts to slide, the ripple is at most 0.08 MPa, 0.03 °/s, 0.02 m/s² and 0.005° either way. Whether to filter the period means further is left to the training environment. `test_propped_machine_whose_tip_slides_hops_within_its_measured_bounds` holds the sliding case (2–8 s and 1–3.3 s, nominal machine): the machine must tilt past 15° and the tip must slide more than 0.3 m, the 0.5 s reaction stays within 3% (0.6 of full command) and 12% (full command) of statics, the tip's RMS ripple below 0.75 and 1.5 mm, its worst peak to peak below 3.5 and 7 mm, and every pressure below its relief. `test_propped_machine_whose_tip_holds_keeps_contact_and_matches_statics` holds the held case over 4 s: the machine must tilt past 10°, the tip move less than 3 mm along the ground and 5 mm in height after landing, the bucket stay in contact on every step, and the 0.1 s reaction stay within 1% of statics from 1.5 s ([issue 42](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/42)).
- **The load's spheres.** Ground features narrower than half the block can poke between its 26 contact spheres, and its edges are rounded to 5 cm.
- **Impact.** A part arriving at speed v overlaps what it hits by up to v × 10 ms / e before the soft contact stops it: 18.4 mm at 5 m/s ([issue 37](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/37)).
- **Rigging.** The sling, hook, master link, lifting anchors and the machine's structure are rigid and cannot break. Surviving a contact or a snatch in the simulation says nothing about whether a real boom, cab, bucket or anchor would survive it; the readings above only report the sling's load against its rating. The ground does not deform and the sling legs do not stretch. The legs are straight lines meeting at one point; they do not wrap around the bucket, and nothing stops them passing through it if the bucket uncurls while hooked. There is no damping in the legs or from the air, so a hanging block sways and spins for longer than it would on a real machine ([issue 38](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/38)).
- **Friction.** There is one coefficient per run for the tracks, one for all of the machine's steel and one for the load. Friction is the same everywhere on the ground, with no difference between static and sliding friction ([issue 39](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/39)). The friction draws are separate functions keyed by seed; a run's reset does not call them yet, because no episode loop exists ([issue 40](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/40)).

## Base controller

`BaseController` follows a bucket-tip path, given as position and pitch over time and turned into joint angles by inverse kinematics. Its command has two parts. The feedforward takes the reference joint speed 0.15 s ahead, which covers the nominal machine's delay and lag, and turns it into a valve opening through the nominal circuit at the measured pose and chamber pressures, so it opens past the open-centre dead zone by as much as the load needs. The feedback adds 0.25 /s times the joint angle error, divided by the joint's full speed at that pose, with no integral term and no dead-zone compensation.

Each joint, seen from the valve, is an integrator behind up to 1.2 s of dead time (0.6 s delay, 0.4 s lag, 0.2 s sensor latency), with a dead zone of up to 25% that the controller does not know, the open-centre dead zone on top of it, and noisy readings. Each of these was tried and rejected because it made the worst corner below hunt or the nominal line worse:

- an integral term, which limit-cycles behind that dead time;
- dead-zone compensation of the feedback, which multiplies the gain near zero error: with the swing compensated the worst-corner machine swung by metres;
- passing feedforward and feedback together through the circuit's inverse, so the feedback also opens past the open-centre dead zone, with or without a feedforward of the pressure the swing needs to accelerate: the nominal line got worse (mean 32 cm, at most 75 cm) and the worst corner with no command dead zone swung by 3.3 m;
- learning each joint's dead zone from motion that stalls under a steady command: the slowest machine ended 0.84 m off and the worst corner swung by 4.5 m.

The oil model made this controller much worse than it was on the earlier speed-command model, where it kept the tip within 1 cm of the line. On the nominal machine it follows a 3.1 m straight line driven in 4 s with a mean tip error of 23 cm and at most 55 cm at 10 Hz (25 and 66 cm at 20 Hz); with 0.5 s of delay the mean grows to 64 cm and the peak to 100 cm (60 and 111 cm at 20 Hz). A 0.6 m circle in 7 s gives a mean of 18 cm and at most 53 cm. Most of the error during motion is the swing lagging: at the small openings a slow swing asks for, the open-centre bypass of pump 2 still passes most of the flow, so the swing motor builds little pressure to accelerate. After the motion, commands smaller than a joint's dead zone do nothing, and a joint whose oil force is below its seal friction stays where it stopped.

The gain is set by the corner where every range is at its worst at once: 0.6 s delay, 0.4 s lag, 0.2 s sensor latency, curve gain 1.1, spool flow 1.2 times rated, the steepest allowed first curve segment, full joint play, the softest oil and sensor noise, with the boom-raise return curve at its standard shape. With its command dead zone at 25% that machine settles to under 1 mm of motion over the last 2 s, 10 s after the line ends. With the dead zone at zero the swing still hunts, moving the tip by 6.6 cm over 2 s, 30 s after the line ends. Over 300 randomly drawn machines at 10 Hz, 10 s after the line ends, 10 move by more than 3 cm over the last 2 s and one by 11 cm, and the tip sits a median 2.15 m (95th percentile 2.95 m, at worst 3.48 m) from its target. With the command dead zones set to zero on the first 100 of those machines, the median falls to 0.86 m (at worst 2.12 m), but 66 move by more than 3 cm and 11 by more than 10 cm, the worst by 19 cm: the dead zone that stops the joints short also stops them hunting. At a gain of 1 /s, on the first 100 of those machines, the median falls to 0.81 m, 2 move by more than 10 cm and the worst by 27 cm. The slowest machine in range (0.6 s delay, 0.4 s lag) is measured with seal friction: over the last second of a 10 s hold after the line ends it is up to 1.04 m from its target, against a peak error of 1.53 m (0.680 of the peak), and it is still closing in, at 1.03 m when the hold ends. It comes to rest 0.99 m short at 20 to 30 s. Without seal friction the same figures are 1.03 m against the same 1.53 m peak (0.670), coming to rest 0.98 m short, so the seals add about 1 cm and it is the dead zones the controller cannot see that leave it metres short. Its test asks that the error over the last second stays below 0.7 of the peak and that the error is still falling. The bound was 0.6 of the peak before seal friction was added; at 0.680 with the seals and 0.670 without, this machine would fail it either way, and the controller is not tuned to win back the difference ([issue 51](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/51)).

[seals]: https://link.springer.com/content/pdf/10.1007/978-3-031-84505-5_6
[parker]: https://promo.parker.com/promotionsite/oring-ehandbook/us/en/ehome/Running-Friction
[zx120]: https://machineryline.kr/img/pdf/7/3/1688885834710464825/KA-EN200ID_ZX120.pdf
[zxman]: https://youfixthis.com/d/hitachi-zaxis-110-110m-120-130-130lcn-125us-135us-135ur-repair-manual-excavator
[iso6015]: https://www.iso.org/standard/12217.html
[iso10567]: https://www.iso.org/standard/32386.html
[catseals]: https://parts.cat.com/en/catcorp/hydraulics/cylinder-seals-kits
[cat313]: https://bandtplanthire.co.uk/wp-content/uploads/2023/07/313GC-TECH.pdf
[mjsoft]: https://mujoco.readthedocs.io/en/stable/computation/index.html#physical-realism-and-soft-contacts
[umd]: https://spacecraft.ssl.umd.edu/academics/788XF24/788XF24L10.tracks.pdf
[geo5]: https://finesoftware.eu/help/geo5/en/table-of-ultimate-friction-factors-for-dissimilar-materials-01/
[cof]: https://www.scribd.com/doc/231835302/Coefficient-of-Friction
[misumi]: https://us.misumi-ec.com/blog/coefficient-of-friction/
[cig]: https://www.shiregroup-idbs.gov.uk/wp-content/uploads/2018/01/CPA-CIG0801-Excavators-Used-as-Cranes-Rev2-090301.pdf
[wll]: https://steelandtube.co.nz/sites/default/files/catalogues/Steel%20%26%20Tube%20Lifting%20Sling%20Working%20Load%20Limit%20Chart_web.pdf
[s3i-chain]: https://www.s3i.co.uk/lifting-chain.php
[vdi6205]: https://vdi.de/en/home/vdi-standards/details/vdibv-bs-6205-lifting-inserts-and-lifting-systems-for-precast-concrete-elements
[s3i]: https://www.s3i.co.uk/master-link-assembly-grade-80-lifting-ring.php
[thiele]: https://thiele.de/en/products/industry/lifting-technology/lifting-products-grade-80/fixed-size-master-links-tab4-for-3-and-4-leg-chain-slings
[mj-integrators]: https://mujoco.readthedocs.io/en/stable/computation/index.html#geintegrators
