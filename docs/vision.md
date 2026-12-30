# Look again at the ground

A driver swings to the dump and the trench leaves the frame. What the camera last saw may no longer be there. This page covers a simulated depth camera on the cab and a map that remembers the ground, notices where the bucket disturbed it and checks again when the trench comes back into view.

The map measures ground. It drives nothing, and the scripted dig it watches ignores it. The camera errors are assumptions, so these results say nothing about accuracy on a real machine.

## Run the comparison

Install the [world](world.md) and use a machine with OpenGL 4.5. Give the command an unused path outside the checkout.

```sh
python -m hma.world.survey ../survey --seed 19 --dx 0.1
python -m hma.world.survey ../survey --seed 19 --dx 0.1 --rebuild
```

The first command records three cases on a training site with the same timing and scores each one. `cut` digs, lifts, swings away, dumps and swings back. `raised` makes the same swing with the bucket held clear of the ground. `parked` stays still. The second command scores the saved recordings again. Leave out `--dx 0.1` for the 25 mm working grid and add `--device cuda:0` to use a GPU.

| File in each case | Contents |
| --- | --- |
| `observations.npz` | Everything the map receives: instruments, depth, both timestamps and the camera calibration with its error |
| `trial.npz` | Commands to replay the true ground. Only the evaluator opens it |
| `map.png` | Before, away and after as camera view, estimate and truth, then the estimated and true change |

`report.json` holds every score. `undetected_change_share` counts changed ground the map missed or could not see, and `compared_share` is the share of columns with a current height both before and after. Three checks reuse the cut with a spoiled log. `hidden` withholds images from the start of the cut to the end of the dump. `early` stamps each exposure one frame too early. `tilted` reports the camera 0.5° nose down.

## What the camera delivers

Pass `camera=True, depth=True` to `Trials`, or to [`Worlds`](trials.md#run-many-sites-at-once) for several sites. Each packet gains `depth_mm`, `depth_time_s`, `camera_matrix` and `camera_pose`. Depth is a 320 × 180 unsigned 16-bit image in millimetres along the optical axis, aligned with RGB, and 0 means no return. It comes from the same exposure as the colour image and arrives two ticks later. [raster.py](../src/hma/world/raster.py) draws it with the bits of MuJoCo's own renderer, checked on an Intel UHD 630. A lost frame repeats the previous depth image with its original `depth_time_s` while colour continues. Depth noise has its own random stream, so instruments and colour stay identical with it on or off. Add `colour=False` to skip drawing the colour image. The other fields keep the same values, and `camera_time_s` stays the exposure clock.

| Assumption in [depth.py](../src/hma/world/depth.py) | Value |
| --- | --- |
| Usable range | 0.6 to 8 m |
| Stereo geometry | 95 mm baseline, matched at 848 pixels across. The delivered image has 320, so this is finer than the image itself could support |
| Disparity noise | 0.06 pixels each plus 0.05 shared by 8 × 8 blocks, in steps of 1/32 |
| Missing depth | 1% of pixels, 1% of blocks, 3% of frames and all occlusion edges |
| Fixed calibration error | 0.15° and 5 mm per axis at the mount, 0.3% in scale |

The mount error sits in the reported `camera_pose`, while the image comes from the exact mount in the simulator. A driver must use the pose in the packet. `hma.world.camera.mount()` returns the true pose and would hide the error.

Rain, dust, sun, vibration, lens distortion, rolling shutter and texture failures are absent.

## How the map stays honest

[onboard.py](../src/hma/world/onboard.py) reads the packets alone. The map starts when the gyro and accelerometer first hold still for half a second, with its origin under the swing axis. Sensor noise can delay that past the scripted second of settling, so a recording holds the arm still until the map has started, for at most 5 s. Each image uses the joint angles measured at its own exposure time. A repeated, stale, unmatched or future-dated image is refused, as is any image after the tracks turn by more than 50 mm. The machine's own nominal shape masks the boom, arm and bucket.

[memory.py](../src/hma/world/memory.py) keeps up to four surfaces in each 50 mm column, so the ground and a raised bucket load can share a location. Each has a height, uncertainty and time last seen. A surface disappears after four images look through it. When the measured bucket position touches the ground, or the bucket tips a load, nearby surfaces become `DISTURBED` until seen again. Ground that was never seen stays `UNKNOWN`. `terrain()` returns the highest surface in each column with its age, uncertainty and state.

The machine sinks into the soil as it digs and no instrument reports it. The map compares ground it has seen at least 16 times with its first settled height and removes the median offset. Yaw and sideways slip of the tracks stay uncorrected.

## What it measured

The patch covers the trench floor plus 0.5 m and was fixed before any estimate existed, along with the goals. A change means at least 50 mm of true height difference between the start of the cut and the return. These are training sites on sand with the scripted dig.

| Site, grid, physics rate | Compared | Height error, 95th percentile | Changed columns missed | Unchanged columns flagged |
| --- | --- | --- | --- | --- |
| 19, 25 mm, 256 Hz | 100% | 25 mm | 5.3% | 0% |
| 19, 25 mm, 512 Hz | 100% | 25 mm | 4.9% | 0% |
| 7, 100 mm, 256 Hz | 83% | 17 mm | 5.7% | 0% |
| 42, 100 mm, 256 Hz | 100% | 18 mm | 6.8% | 0% |
| Goal | at least 70% | at most 50 mm | at most 10% | at most 2% |

Site 7 compares less because the bucket swings in about 0.3 m above ground the map has not seen. Within 0.3 m the map assumes a touch, and there the measured height dips just below it, so 17% of the patch starts as `DISTURBED`.

The raised and parked cases flagged no change in the patch. Parked compares 78% to 84% of the patch because the bucket hides the rest. The first version missed 13.6% on site 19 at 100 mm and failed. The sinking correction came from that failure, and sites 7 and 42 were first recorded after it was in place.

The spoiled logs show where the map breaks.

- **Hidden cut.** 75% to 85% of the patch turns `DISTURBED`. Of the columns still marked `CURRENT`, 2% to 9% are wrong by more than 50 mm because soil moved beyond the assumed contact margin. The return view repairs them.
- **Time stamps 62.5 ms early.** Missed change rises to between 15% and 18% and every site fails at least one goal.
- **Camera tilted 0.5°.** The 95th percentile height error rises to as much as 64 mm and the stated uncertainty is far too small on site 19. The measured change hardly moves, because the same error appears before and after.

Beyond the patch, 1% to 2% of current columns are wrong by more than 50 mm.

## Use it during a trial

Feed every packet once, in delivery order, starting with the one from `reset`.

```python
from hma.world.memory import CURRENT, Memory
from hma.world.onboard import Onboard

onboard, memory = Onboard(), Memory()

def remember(packet):
    tool, exposure = onboard.update(packet)
    if tool is not None:
        memory.touch(tool)
    if exposure is not None:
        memory.fuse(exposure)

def ground():
    view = memory.terrain()
    return view["height"], view["state"] == CURRENT, onboard.now_s - view["seen_s"]
```

Arrays are indexed `[ix, iy]` over ±10 m. A disturbed column keeps its old height for reference, so check the state before using it. Nothing is mapped until the gyro and accelerometer have held still for half a second. Hold the arm still until `onboard.start_s` is set, or the map levels itself on a moving machine. Heights are relative to the machine at that moment, about 24 mm below the site datum after it settles. No sensor reports that offset, so a driver needs a surveyed start to compare the map with its assignment. On one desktop CPU core a packet with a new image takes about 2 ms and reading `terrain()` about as long again. A control tick is 31 ms. The loops in `mapping.py` are compiled the first time they run on a machine, which takes about ten seconds once.

## Why a small map

The same delivered images, masks and corrected poses went through Open3D 0.20, nvblox 0.0.10 and this map at 50 mm. This was a one-off run on a 100 mm recording of site 19, scored on the same patch with the 50 mm rule alone. The scripts are not in the repository. Both libraries average new depth into old, so ground that drops keeps part of its former surface. A change of at least 50 mm was missed in 65% of columns with Open3D, 28% with nvblox and 4% here. After erasing the cells the bucket touched, those shares were 8%, 3% and 3%, and nvblox had the lowest height error. Contact cannot explain a bank that slumps by itself. This map also reports age and uncertainty and runs without a GPU. nvblox is the first candidate for a larger map on a GPU, with the erasing step kept.
