# V2 excavator geometry

Use the 12,000 kg ZX120 configuration with a 4.60 m boom, 2.52 m arm, 500 mm triple-grouser shoes, 2,450 kg counterweight and 0.45 m³ ISO-heaped bucket. Keep the V1 light-grey paint, exposed steel rods and visible linkage. Preserve the outlines of the boom and arm. The largest corrections are at the rear corners and the bucket.

The [Hitachi ZX120 brochure KA-EN200ID, printed pages 4–5][parts] specifies the configuration and components. [Page 6][drawing] gives the dimensioned front and side views, transport pose and working ranges. The [PWRI model][pwri] supplies the detailed joint geometry. The two sources describe different geometry in places. Use the brochure for the selected machine's dimensions. Treat the PWRI pivots and stops as provisional wherever the brochure gives no measurement.

## What to keep

All dimensions below are in millimetres unless stated otherwise. The decisions apply to the [13 V1 visual meshes][assets]. A kept mesh still needs separate collision and mass properties. Keep the [source attribution and licence][notice] with derived geometry.

| Mesh | Decision | Evidence and scope |
| --- | --- | --- |
| `crawler.obj` | Repair | Retain shoe detail. Centre the two runs on the specified gauge, separate moving parts and correct the side protrusions. See the footprint below. |
| `body.obj` | Repair | Retain the cab styling. Rebuild the rear contour around the swing axis. Check mirrors, rails and roof separately against the drawing datums. |
| `boom.obj` | Keep | The model's pivot spacing is 4,600. Preserve the paired cylinder mounts and verify pin seating on assembly. |
| `arm.obj` | Repair | The 2,519 pivot spacing is within 1 of the nominal 2,520. Retain the outline and detail the side-link mount. Its pin axis crosses flat faces at Y ≈ ±77, with no local pin detail. |
| `bucket.obj` | Rebuild | Five teeth are present, but the entire mesh spans only 701. The selected five-tooth, 400 kg bucket is 850 without side cutters and 970 with them. Rebuild the cavity, cutting edge and tooth locations. |
| `boom_barrel.obj` | Keep | Paired outer shells. Check clearance with the larger rods. |
| `boom_rod.obj` | Repair | Both shafts need the specified 70 diameter in place of 60. Preserve the pair spacing. |
| `arm_barrel.obj` | Keep | Outer shell aligns with the rod at its mouth. The internal bore comes from the specification. |
| `arm_rod.obj` | Keep | Measured diameter 80 matches the specification. |
| `bucket_barrel.obj` | Repair | The shell begins 14.3 along its axis from the mounting origin. Check the end fitting and clearance for the larger rod. |
| `bucket_rod.obj` | Repair | Change diameter from 60 to 70. |
| `side_link.obj` | Repair | Preserve the fitted 492.2 pin spacing. Resolve eight open edges before using the surface as a solid. |
| `bucket_link.obj` | Keep | Preserve the fitted 465.6 pin spacing and recheck the mating pin on the new bucket. |

### Footprint and clearance

| Drawing dimension | Target | V1 visual measurement |
| --- | ---: | --- |
| A · tumbler centres | 2,880 | The V1 [mechanical model][mass] uses ±1,440. Wheel centres need independent identification on the mesh. |
| B · undercarriage length | 3,580 | 3,585 across all vertices |
| H / I / J · track gauge / shoe width / undercarriage width | 1,990 / 500 / 2,490 | 1,979 / 502 / 2,481 across the bottom shoes |
| D / D′ · rear sweep radius / rear length | 2,130 / 2,130 | 2,498 / 2,209 |
| E / K · upper width / overall width | 2,460 / 2,500 | Rear section alone spans 2,600 at x less than −1,900. The full body mesh including accessories spans 3,109. |
| F · cab height | 2,740 | Highest body vertex is at 3,501 above the model origin. Identify the roof separately from attachments. |
| C / G / N · counterweight clearance / ground clearance / track height | 890 / 440 / 790 | Compare without shoe lugs. The highest crawler vertex includes the central support. |
| L / M · transport length / boom height | 7,610 / 2,680 | Requires the illustrated transport pose. |

Each side of the specified machine has 44 shoes, seven lower rollers and one standard upper roller. The entire crawler mesh spans 2,890. Only 56 vertices lie more than 1,300 from the centre plane, at heights 362–491. Uniform scaling would shrink the shoes too. The rear corner at (−2,190, −1,202) in the upper frame sweeps 368 beyond the specified tail radius. Moving the back forward by 79 alone would leave the corners too wide.

The V1 cutting-edge sites span 610 across the outer teeth. This is a different measurement from overall bucket width. The heaped rating includes material above the rim. It cannot be checked by filling a closed mesh to the rim.

## Joint and cylinder geometry

The machine frame starts at ground level under the swing axis. X points forward, Y left and Z up. The [V1 chain][xml] places the continuous swing joint at (0, 0, 1,000). The boom pivot is (140, −164.43, 424) relative to it, giving a ground height of 1,424. The following joints rotate about local Y. The boom has a fixed +90° frame rotation before its joint rotation.

| Joint | V1 limits | Offset along outgoing local Z | Cylinders × bore / rod diameter | Calculated pin distance over travel |
| --- | --- | ---: | --- | ---: |
| Boom | −70° to +44° | 4,600 to arm | 2 × 105 / 70 | 1,506–2,459 |
| Arm | +30° to +152° | 2,519 to bucket | 1 × 115 / 80 | 1,652–2,811 |
| Bucket | −33° to +143° | 1,230 to reference tip | 1 × 100 / 70 | 1,358–2,213 |

The [mount coordinates][pins] are in the named link frames. The boom pair uses a centre-plane calculation with the two cylinders about 273 either side. The two bucket links connect the arm and bucket pins to a common moving pin. Across 10,001 evenly spaced bucket angles, the calculated distances from that pin stayed within 0.001 of both fitted lengths. This checks linkage closure, leaving clearance, physical travel stops and cylinder strokes unverified. In V1 the [renderer][render] positions these parts without giving them contact geometry.

### Working range cross-check

The reference point is the V1 `bucket_tip` site, with a stationary base, zero swing and no collision restrictions. Reach is horizontal distance from the swing axis, including the 164.43 lateral offset. The drawing excludes shoe lugs. A site can differ from the actual tooth surface.

| Page 6 dimension | Target | V1 site | Boom, arm, bucket angles in degrees |
| --- | ---: | ---: | --- |
| A · maximum reach | 8,270 | 8,269 | −10.5214, 30, −19.4786 |
| A′ · reach at ground height | 8,140 | 8,143 | −0.4306, 30, −19.4786 |
| B · maximum digging depth | 5,570 | 5,520 | 44, 46, 0 |
| C · maximum cutting height | 8,570 | 8,542 | −70, 30, −33 |

The first two poses align the tip with the line from boom foot to bucket pin at minimum arm bend. Rotate that line down until the tip reaches the ground for A′. Depth is 50 short and cutting height 28 short. Check the replacement tooth profile and ground datum before changing joint limits. The drawing's dump heights (6,160 maximum and 2,040 minimum), minimum front swing radius (2,340) and vertical-wall digging depth (5,020) require the bucket orientation or swept outline. A tip-only reach calculation does not establish those values.

## Measurement method

- The baseline is [V1 at release][assets]. Rebuilding the 13 OBJ files and the XML with [the converter][convert] from the pinned PWRI checkout reproduced their text with line endings normalised. Run the converter in a disposable copy because it writes the assets. The [pin extractor][extract] also needs the upstream history before `31e8ae6`. The fitted pin spacings reproduce to 0.1 mm.
- Read the OBJ `v` records in metres before MuJoCo recentres meshes. Use the span on each axis. For shoes, select vertices below 5 mm and take the midpoint of each side's Y extremes. For rear sweep, maximise the horizontal radius of body vertices behind the swing axis. For each rod, measure the largest chord on the end ring at local Z = 0, separating the boom pair by the sign of Y.
- An open edge belongs to one triangle after welding identical positions. The crawler, body, boom, arm, bucket and side link have open edges. Even a closed visual shell can have internal or overlapping faces. To inspect the arm mount, intersect the Y-parallel line through local (X, Z) = (−30.6, 2,175.7) with the arm triangles. The nearest vertex in that projection is 231 away.
- Sample each [cylinder length][pins] over 10,001 angles including both stops. Compare [forward kinematics][fk] with the MuJoCo site at seven evenly spaced angles per joint and four swing headings (−90°, 0°, 45°, 180°). All 1,372 poses agreed within 0.001 mm. This establishes consistency between two implementations of the same chain. The manufacturer comparisons above are the independent checks.

[parts]: https://machineryline.info/img/pdf/2/0/1734418340714314963/KA-EN200ID_ZX120.pdf#page=3
[drawing]: https://machineryline.info/img/pdf/2/0/1734418340714314963/KA-EN200ID_ZX120.pdf#page=4
[pwri]: https://github.com/pwri-opera/zx120_ros/tree/952ce99bf86991a6d3cfd351b12e1ab2686850fd/zx120_description
[assets]: https://github.com/GabrielEzerzer/heavy-machinery-autonomy/tree/v1.0.0/src/hma/machine/assets
[notice]: ../src/hma/machine/assets/NOTICE
[mass]: ../src/hma/machine/mass.py
[xml]: ../src/hma/machine/assets/excavator.xml
[pins]: ../src/hma/machine/cylinders.py
[render]: ../src/hma/machine/render.py
[convert]: ../src/hma/machine/convert.py
[extract]: ../src/hma/machine/pins.py
[fk]: ../src/hma/machine/kinematics.py
