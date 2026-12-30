"""Read the force splits that bearing_split.py saved.

    python bearing_read.py stages RUN.npz ...          means and peaks by stage, and at any --at=STEP
    python bearing_read.py lip FINE.npz COARSE.npz STEP    where on the bucket the spring force sits, and the bed there

All numbers are the upward force on the steel. Load is the soil in the bucket at the end of the stage.
"""

import json
import sys

import bearing_split as B
import numpy as np

from hma.world import shell as S
from hma.world.articulation import articulated_model


def stages(*words):
    at = [int(w[5:]) for w in words if w.startswith("--at=")]
    runs = {w: np.load(w) for w in words if not w.startswith("--")}
    spans, last = [], 0
    for name, end in json.loads(next(iter(runs.values()))["ends"].item()):
        spans.append((name, last, end + 1))
        last = end + 1
    print("stage | run | mean N, peak N, spring N, damping N, area m2, displaced L, load kg")
    for name, lo, hi in spans + [(f"step {i}", i, i + 1) for i in at]:
        for path, d in runs.items():
            first, rows = int(d["first"]), d["rows"]
            r = rows[lo - first : hi - first] if lo >= first else rows[:0]
            t = r[:, 10:].reshape(len(r), len(d["parts"]), len(d["terms"])).sum(1)
            if len(r) == hi - lo and t[:, 8].max() > 0:
                m = t.mean(0)
                print(f"{name} | {path} | {r[:, 5].mean():.0f} {r[:, 5].max():.0f} {m[0]:.0f} {m[1]:.0f} {m[8]:.3f} {1e3 * m[9]:.2f} {r[-1, 9]:.1f}")


def lip(fine, coarse, step):
    step, data = int(step), [np.load(p) for p in (fine, coarse)]
    pose, q = data[0]["pose"][step][:3], data[0]["pose"][step][3:]

    def turn(v):
        return v + 2 * np.cross(q[:3], np.cross(q[:3], v) + q[3] * v)

    points = S._samples(articulated_model(tracks=True, soil_dx=0.025), S._YIELD_DEPTH / 3)[0]
    tip = turn(np.array([0, 0, S.BUCKET_LENGTH])) + pose
    way = B.paths.twists(data[0]["pose"], int(data[0]["hz"]))[step][3:5]
    way /= np.linalg.norm(way)
    ahead = ((turn(points) + pose)[:, :2] - tip[:2]) @ way
    met = [d[f"met_{step}_samples"] for d in data]
    print(f"lip at {1e3 * tip[2]:.0f} mm\ndistance ahead of the lip mm | spring N, fine and coarse | mean overlap mm, fine and coarse")
    for lo in np.arange(-0.7, 0.05, 0.05):
        k = (ahead >= lo) & (ahead < lo + 0.05)
        print(f"{1e3 * lo:.0f} |", *(f"{s[k, 0].sum():.0f}" for s in met), "|", *(f"{1e3 * s[k, 9].sum() / max(s[k, 8].sum(), 1e-9):.0f}" for s in met))
    for d in data:
        h, dx = d[f"met_{step}_height"], float(d["dx"])
        where = [tip[:2] + s * way for s in np.arange(-0.4, 0.2, 0.05)]
        print(f"{1e3 * dx:g} mm bed from 400 mm behind the lip, every 50 mm:", *(f"{1e3 * h[tuple(np.floor(w / dx + len(h) / 2).astype(int))]:.0f}" for w in where))


if __name__ == "__main__":
    {"stages": stages, "lip": lip}[sys.argv[1]](*sys.argv[2:])
