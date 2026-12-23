# The machine

`hma.machine` holds the converted source model, joint geometry, cylinders, ratings and mass budgets that the [simulator](world.md) builds on. The [geometry study](excavator-geometry.md) compares them with the ZX120 drawing.

## Cylinders

[cylinders.py](../src/hma/machine/cylinders.py) holds the boom, arm and bucket cylinders: their mounting pins in the model's link frames, their sizes and main relief pressure, and each cylinder's length and lever arm (the rate of change of length with joint angle) as functions of the joint angle. The bucket cylinder works through the bucket's four-bar linkage, so its lever arm varies most. `python -m hma.machine.pins <zx120_ros checkout>` rebuilds the pin table from the source model: pins from its `zx120.xacro` before commit 31e8ae6 (the cylinder joints were later removed), the two rod-end pins and both link lengths fitted on its meshes. The boom's two cylinders sit 0.273 m either side of the boom's centre plane, where the pins in the table lie: the clevises on the upper structure (0.2728 m) and the eyes of the source's two-cylinder boom mesh (0.2728 m at the barrel, 0.2739 m at the rod) agree, and the rod eyes fall within the pin bosses on the boom.

| Cylinder | Count, bore, rod | Head / rod area | Stroke over the joint range | Lever arm over the range |
|---|---|---|---|---|
| Boom | 2 × 105 mm, 70 mm | 173.2 / 96.2 cm² (1.80) | 1.506–2.459 m (0.953 m) | 0.272–0.571 m; extending raises |
| Arm | 1 × 115 mm, 80 mm | 103.9 / 53.6 cm² (1.94) | 1.652–2.811 m (1.159 m) | 0.279–0.666 m; extending crowds |
| Bucket | 1 × 100 mm, 70 mm | 78.5 / 40.1 cm² (1.96) | 1.358–2.213 m (0.855 m) | 0.096–0.391 m; extending curls |

Sizes and the 34.3 MPa main relief pressure are from the [ZX120 spec sheet][zx120]. Strokes are not published. Each range's retracted length exceeds its stroke by 0.49 to 0.55 m, which fits one cylinder.

A joint's torque limit is the cylinder's force at relief pressure times its lever arm: pressure × head area pushing, pressure × rod area pulling. Moving one pin 1 cm in its worst direction changes the lever arm, and the torque limit with it, by at most 1.29 cm on the boom (3.5% at 44°), 1.33 cm on the arm (3.4% at 30°) and 1.15 cm on the bucket (6.1% at full open, 4.7% at full curl). A 1 cm error in either bucket link length changes the bucket lever arm by up to 2.8 to 4.7%, depending on the link and the sign of the error.

**Digging forces** ([ISO 6015][iso6015]: the force at the bucket teeth at the position of greatest moment, at relief pressure). Bucket: 105.4 kN·m at the model's 1.230 m tip radius is 85.7 kN, against 86 kN (SAE) and 99 kN (ISO) on the spec sheet; 99 kN would need a radius of 1.064 m. Arm: 237.1 kN·m over 3.680 m from the arm pivot to the tip is 64.4 kN, against 65 kN (ISO) and 63 kN (SAE). The spec sheet does not say what makes its ISO and SAE figures differ.

The [cylinder tests](../tests/test_machine_cylinders.py) repeat this comparison. They also check each lever arm against the numerical derivative of the cylinder's length.

**Uncertain geometry.** The source model's two versions place the boom pivot 11 cm apart; the pins follow the meshes, which sit 1.5 to 4.5 cm from the model's joints. The bucket's H-link length, fitted on its mesh at 0.4656 m, is uncertain by about 5 mm.

## Mass

[mass.py](../src/hma/machine/mass.py) holds the budgets. They add up to the published operating weight, 12,000 kg, with 500 mm shoes, the 2.52 m arm, a 0.45 m³ bucket and the 2,450 kg counterweight ([spec sheet][zx120]).

| Part | Mass, kg | Source |
|---|---|---|
| Counterweight; boom with arm cylinder; arm with bucket cylinder; bucket | 2,450; 1,220; 600; 400 | [ZX120 spec sheet][zx120] |
| Fuel, 250 L | 205 | Tank size from the [spec sheet][zx120]; diesel at 0.82 kg/L, assumed |
| Operator | 75 | Assumed, the usual operating-weight convention |
| Track chains with 500 mm shoes, both sides | 1,540 | [Cat 313 GC spec sheet][cat313], a 13 t machine with the same 1,990 mm gauge and shoe width |
| Two boom cylinders | 240 | [Cat 313 GC spec sheet][cat313] |
| Lower frame with rollers; swing frame; rest of the upper structure | 2,089; 989; 2,193 | The remaining 5,270 kg, split in the Cat 313 GC's proportions (2,620, 1,240 and 2,750 kg) |

Hitachi's own figures disagree by 147 kg. Its basic machine (9,500 kg) and front (2,220 kg) leave 280 kg for fuel, oils, coolant and operator. Item by item those come to 427 kg: fuel 205, hydraulic oil 113, engine oil 14, coolant 20 and operator 75, at assumed densities. The model keeps the 12,000 kg total.

Only the masses from the spec sheets are sourced. [balance.py](../src/hma/world/balance.py) places the parts, and [the simulator guide](world.md#mass-and-balance) gives the resulting split by body.

## Boom clearance pieces

[collision.py](../src/hma/machine/collision.py) cuts the boom mesh into seven convex pieces along its length. Each piece is the convex hull of the mesh inside its region. The simulator uses them to reject poses where the boom would meet the machine. Sampled every 1 cm over the mesh, the hulls stand 2.0 cm outside it at the median, 8.9 cm at the 95th percentile and 14.2 cm at most. A [test](../tests/test_machine_collision.py) checks that no boom vertex lies more than 1 cm outside every piece.

[zx120]: https://machineryline.kr/img/pdf/7/3/1688885834710464825/KA-EN200ID_ZX120.pdf
[iso6015]: https://www.iso.org/standard/12217.html
[cat313]: https://bandtplanthire.co.uk/wp-content/uploads/2023/07/313GC-TECH.pdf
