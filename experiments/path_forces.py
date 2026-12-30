"""Which part of the bucket carries the peak force on a recorded path, and when do cell sizes part?

    python path_forces.py run OUT.npz RECORDING.npz DX HZ LAST_STAGE
    python path_forces.py compare FINE.npz OTHER.npz ...

run follows the path as hma.world.paths does and keeps the lip force without the load, and the force on the rest of the
bucket steel, at every physics step up to the end of LAST_STAGE. compare gives each stage's peak, its split and time,
and the first time in a stage that the total stays over 10% of the fine run's stage peak away from it for 1/16 s.
"""

import json
import sys

import numpy as np


def run(out, recording, dx, hz, last):
    from hma.world import paths
    from hma.world.articulation import articulated_model
    from hma.world.material import SOILS
    from hma.world.recording import provenance

    dx, hz = float(dx), int(hz)
    material = paths._frames(recording)[4][2]
    pose, ends = paths.recorded(recording, hz)
    many = next(step for name, step in ends if name == last) + 1
    bed = paths.Bed(articulated_model(tracks=True, soil_dx=0.025), dx, hz, size=20, device="cpu", soil=SOILS[material])
    rows = np.zeros((many, 7))
    for i, (p, twist) in enumerate(zip(pose[:many], paths.twists(pose, hz)[:many], strict=True)):
        lip, steel, load = bed.step(p, twist)
        rows[i] = *(lip[3:] + [0, 0, 9.81 * load]), *steel[3:], load
    bed.tool.check()
    np.savez(out, rows=rows, pose=pose[:many], ends=json.dumps(ends), dx=dx, hz=hz, source=json.dumps(provenance("cpu"), default=str))


def compare(*names):
    data = [np.load(n) for n in names]
    hz, ends = int(data[0]["hz"]), json.loads(data[0]["ends"].item())
    if any(int(d["hz"]) != hz or not np.array_equal(d["pose"], data[0]["pose"]) for d in data):
        raise SystemExit("the paths or rates differ")
    totals = [np.linalg.norm(d["rows"][:, :3] + d["rows"][:, 3:6], axis=1) for d in data]
    begin = 0
    for stage, step in ends:
        if step >= len(totals[0]):
            break
        part = slice(begin, step + 1)
        begin = step + 1
        fine = totals[0][part]
        if fine.max() < 1000:
            continue
        print(stage, f"{part.start / hz:.2f} to {step / hz:.2f} s")
        for d, total in zip(data, totals, strict=True):
            i = part.start + int(total[part].argmax())
            lip, steel = (np.linalg.norm(d["rows"][i, k : k + 3]) / 1e3 for k in (0, 3))
            away = np.abs(total[part] - fine) > 0.1 * fine.max()
            run = np.convolve(away, np.ones(hz // 16), "valid") == hz // 16
            first = "never" if not run.any() else f"{(part.start + int(run.argmax())) / hz:.3f} s"
            print(
                f"  {float(d['dx']) * 1e3:.0f} mm: peak {total[i] / 1e3:.2f} kN at {i / hz:.3f} s (tick {i / hz * 32:.1f}), "
                f"lip {lip:.2f}, steel {steel:.2f}; stage peaks lip {np.linalg.norm(d['rows'][part, :3], axis=1).max() / 1e3:.2f} "
                f"steel {np.linalg.norm(d['rows'][part, 3:6], axis=1).max() / 1e3:.2f}; mean {total[part].mean() / 1e3:.2f}; "
                f"apart from {first}"
            )


if __name__ == "__main__":
    dict(run=run, compare=compare)[sys.argv[1]](*sys.argv[2:])
