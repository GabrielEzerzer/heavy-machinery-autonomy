# Look again at the ground

A driver swings to the dump and the trench leaves the frame. What the camera last saw may no longer be there. This page covers a simulated depth camera on the cab and a map that remembers the ground, notices where the bucket disturbed it and checks again when the trench comes back into view.

The map measures ground. It drives nothing, and the scripted dig it watches ignores it. The camera errors are assumptions, so these results say nothing about accuracy on a real machine.

## Run the comparison

Install the [world](world.md) and use a machine with OpenGL. Give the command an unused path outside the checkout.

```sh
python -m hma.world.survey ../survey --seed 19 --dx 0.1
python -m hma.world.survey ../survey --seed 19 --dx 0.1 --rebuild
```

The first command records three cases on a training site with the same timing and scores each one. `cut` digs, lifts, swings away, dumps and swings back. `raised` makes the same swing with the bucket held clear of the ground. `parked` stays still. The second command scores the saved recordings again. Leave out `--dx 0.1` for the 25 mm working grid and add `--device cuda:0` to use a GPU.

| File in each case | Contents |
| --- | --- |
| `observations.npz` | Everything the map receives: instruments, depth, both timestamps and the nominal camera calibration |
| `trial.npz` | Commands to replay the true ground. Only the evaluator opens it |
| `map.png` | Before, away and after as camera view, estimate and truth, then the estimated and true change |

`report.json` holds every score. Unknown columns stay in the denominator as `compared_share`. Three checks reuse the cut with a spoiled log. `hidden` withholds images from the start of the cut to the end of the dump. `early` stamps each exposure one frame too early. `tilted` reports the camera 0.5° nose down.

## What the camera delivers

Pass `camera=True, depth=True` to `Trials`. Each packet gains `depth_mm`, `depth_time_s`, `camera_matrix` and `camera_pose`. Depth is a 320 × 180 unsigned 16-bit image in millimetres along the optical axis, aligned with RGB, and 0 means no return. It comes from the same exposure as the colour image and arrives two ticks later. A lost frame repeats the previous depth image with its original `depth_time_s` while colour continues. Depth noise has its own random stream, so instruments and colour stay identical with it on or off.

| Assumption in [depth.py](../src/hma/world/depth.py) | Value |
| --- | --- |
| Usable range | 0.6 to 8 m |
| Stereo geometry | 95 mm baseline, matched at 848 pixels across. The delivered image has 320, so this is finer than the image itself could support |
| Disparity noise | 0.06 pixels each plus 0.05 shared by 8 × 8 blocks, in steps of 1/32 |
| Missing depth | 1% of pixels, 1% of blocks, 3% of frames and all occlusion edges |
| Fixed calibration error | 0.15° and 5 mm per axis at the mount, 0.3% in scale. The packet reports nominal values |

Rain, dust, sun, vibration, lens distortion, rolling shutter and texture failures are absent.

## How the map stays honest

[onboard.py](../src/hma/world/onboard.py) reads the packets alone. The map starts when the gyro and accelerometer first hold still, with its origin under the swing axis. Each image uses the joint angles measured at its own exposure time. A repeated, stale, unmatched or future-dated image is refused, as is any image after the tracks turn by more than 50 mm. The machine's own nominal shape masks the boom, arm and bucket.

[memory.py](../src/hma/world/memory.py) keeps up to four surfaces in each 50 mm column, so the ground and a raised bucket load can share a location. Each has a height, uncertainty and time last seen. A surface disappears after four images look through it. When the measured bucket position touches the ground, or the bucket tips a load, nearby surfaces become `DISTURBED` until seen again. Ground that was never seen stays `UNKNOWN`. `terrain()` returns the highest surface in each column with its age, uncertainty and state.

The machine sinks into the soil as it digs and no instrument reports it. The map compares ground it has seen at least 16 times with its first settled height and removes the median offset. Yaw and sideways slip of the tracks stay uncorrected.

## Why a small map

The same delivered images, masks and poses went through Open3D 0.20, nvblox 0.0.10 and this map at 50 mm on one training site. Both libraries average new depth into old, so ground that drops keeps part of its former surface. A change of at least 50 mm was missed in 65% of columns with Open3D, 28% with nvblox and 4% here. After erasing the cells the bucket touched, those shares were 8%, 3% and 3%, and nvblox had the lowest height error. Contact cannot explain a bank that slumps by itself. This map also reports age and uncertainty and runs without a GPU. nvblox is the first candidate for a larger map on a GPU, with the erasing step kept.
