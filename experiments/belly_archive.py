"""Which archived digs would the wider belly check stop, and what stands over the soil that stops them?

    python belly_archive.py OUT.json SECONDS FOLDER ...

Geometry only, at the recorded 32 Hz frames; the solver also checks between them. For every column whose centre is
under the plate: does its top pass the plate, did one of the nine old points already see it, and is there chassis
metal, another fixed part or nothing above it. `metal` counts soil inside the visible chassis whatever a guard says.
"""

import hashlib
import json
import sys
import time
from pathlib import Path

import mujoco as mj
import numpy as np

from hma.world.articulation import articulated_model
from hma.world.scenario import Scenario

out, limit, folders = Path(sys.argv[1]), float(sys.argv[2]), sys.argv[3:]
start, HX, HY, STEP = time.time(), 0.75, 0.745, 0.02
m = articulated_model(tracks=True, soil_dx=0.1)
d = mj.MjData(m)
mj.mj_resetDataKeyframe(m, d, 0)
d.qpos[:7] = 0, 0, 0, 1, 0, 0, 0
mj.mj_kinematics(m, d)
g = m.geom("chassis").id
own = {k for k in range(m.ngeom) if m.geom_bodyid[k] == m.body("base").id}
grid = np.arange(-1.2, 1.2001, STEP)
up = np.array([0.0, 0, 1])
low, other, names = np.full((len(grid),) * 2, np.inf), np.full((len(grid),) * 2, np.inf), set()
for a, x in enumerate(grid):
    for b, y in enumerate(grid):
        r = mj.mj_rayMesh(m, d, g, np.array([x, y, -1.0]), up, None)
        if r >= 0:
            low[a, b] = r - 1
        z = 0.05
        for _ in range(8):
            hit = np.array([-1], np.int32)
            r = mj.mj_ray(m, d, np.array([x, y, z]), up, None, 1, -1, hit, None)
            if r < 0 or z + r > 0.7:
                break
            z += r + 1e-4
            if hit[0] in own and hit[0] != g:
                other[a, b] = z
                names.add(m.geom(hit[0]).name or f"geom {hit[0]}")
                break
print(
    "chassis map",
    np.isfinite(low).mean().round(3),
    "other fixed parts under 0.7 m",
    sorted(names),
    round(time.time() - start, 1),
    "s",
)
SUB = (np.arange(5) + 0.5) / 5 - 0.5


def read(path):
    with np.load(path, allow_pickle=False) as a:
        if "w0_frames" in a.files:
            c = json.loads(a["config"].item())
            for i, job in enumerate(c["jobs"]):
                if f"w{i}_frames" in a.files:
                    yield (
                        f"w{i}",
                        float(c["dx"]),
                        Scenario(**job).bed(c["dx"]),
                        *(a[f"w{i}_{k}"] for k in ("frames", "offsets", "cells", "values")),
                    )
        elif {"frames", "offsets", "cells", "values", "dx"} <= set(a.files):
            n = round(20 / float(a["dx"]))
            yield (
                "",
                float(a["dx"]),
                np.zeros((n, n), np.float32),
                *(a[k] for k in ("frames", "offsets", "cells", "values")),
            )


def scan(dx, bed, frames, offsets, cells, values):
    n = len(bed)
    flat = np.array(bed, np.float32).ravel()
    reach = int(np.ceil(1.06 / dx))
    k = np.arange(-reach, reach + 1)
    row = dict(
        dx=dx,
        frames=len(frames),
        old=0,
        new=0,
        only_new=0,
        metal=0,
        metal_unseen=0,
        least_gap_mm=np.inf,
        kinds={},
        first=None,
        deepest_metal_mm=0.0,
    )
    for f, q in enumerate(frames[:, :7]):
        flat[cells[offsets[f] : offsets[f + 1]]] = values[offsets[f] : offsets[f + 1], 0]
        R = np.zeros(9)
        mj.mju_quat2Mat(R, q[3:7] / np.linalg.norm(q[3:7]))
        R = R.reshape(3, 3)
        o = q[:3]
        p = o + R @ [0, 0, 0.42]
        i, j = np.meshgrid(*(int(np.floor((p[c] + 10) / dx)) + k for c in (0, 1)), indexing="ij")
        if i.min() < 0 or j.min() < 0 or i.max() >= n or j.max() >= n:
            continue
        top = flat.reshape(n, n)[i, j].astype(float)
        x, y = ((v - (n - 1) / 2) * dx for v in (i, j))
        plate = p[2] - (R[0, 2] * (x - p[0]) + R[1, 2] * (y - p[1])) / R[2, 2]
        at = np.stack((x - p[0], y - p[1], plate - p[2]), -1) @ R
        under = (abs(at[..., 0]) <= HX) & (abs(at[..., 1]) <= HY)
        gap = plate - top
        row["least_gap_mm"] = min(row["least_gap_mm"], 1e3 * float(gap[under].min()))
        nine = np.zeros_like(under)
        for a in (-0.75, 0, 0.75):
            for b in (-0.55, 0, 0.55):
                s = o + R @ [a, b, 0.42]
                u, v = (int(np.floor((s[c] + 10) / dx)) - (i[0, 0], j[0, 0])[c] for c in (0, 1))
                if 0 <= u < len(k) and 0 <= v < len(k) and top[u, v] > s[2]:
                    nine[u, v] = True
        fresh = under & (gap < 0)
        old, new = nine.any(), fresh.any()
        row["old"] += int(old)
        row["new"] += int(old or new)
        row["only_new"] += int(new and not old)
        near = np.argwhere((gap < 0.12) & (abs(at[..., 0]) < 1.05) & (abs(at[..., 1]) < 0.85))
        touched = False
        for u, v in near:
            px, py = (
                w.ravel()
                for w in np.meshgrid(x[u, v] + SUB * dx, y[u, v] + SUB * dx, indexing="ij")
            )
            t = (np.stack((px, py, np.full(25, top[u, v])), -1) - o) @ R
            a, b = (
                np.clip(np.rint((t[:, c] + 1.2) / STEP).astype(int), 0, len(grid) - 1)
                for c in (0, 1)
            )
            deep = np.where(np.isfinite(low[a, b]), t[:, 2] - low[a, b], -1).max()
            if deep > 0:
                touched = True
                row["deepest_metal_mm"] = max(row["deepest_metal_mm"], 1e3 * float(deep))
            if fresh[u, v]:
                part = np.isfinite(low[a, b]).mean()
                kind = (
                    "metal, touched"
                    if deep > 0
                    else "metal, not touched"
                    if part
                    else "other part"
                    if np.isfinite(other[a, b]).any()
                    else "opening"
                )
                row["kinds"][kind] = row["kinds"].get(kind, 0) + 1
        row["metal"] += int(touched)
        row["metal_unseen"] += int(touched and not (old or new))
        if (new and not old) and row["first"] is None:
            row["first"] = f
    return row


if __name__ == "__main__":
    seen, rows, skipped, late, manifest = set(), [], [], [], {}
    for path in [
        p
        for folder in folders
        for p in sorted(Path(folder).rglob("*.npz"))
        if p.stat().st_size > 2e5
    ]:
        if time.time() - start > limit:
            late.append(str(path))
            continue
        manifest[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        try:
            for w, dx, bed, *a in read(path):
                key = hashlib.sha256(a[0].tobytes()).hexdigest()
                if key in seen:
                    continue
                seen.add(key)
                rows.append(dict(file=str(path), world=w, frames_sha256=key, **scan(dx, bed, *a)))
                r = rows[-1]
                if r["old"] or r["new"] or r["metal"]:
                    print({k: v for k, v in r.items() if k != "frames_sha256"}, flush=True)
        except Exception as e:
            skipped.append((str(path), repr(e)[:120]))
    s = dict(
        recordings=len(rows),
        frames=sum(r["frames"] for r in rows),
        by_dx={str(x): sum(r["dx"] == x for r in rows) for x in {r["dx"] for r in rows}},
        old=sum(r["old"] > 0 for r in rows),
        new=sum(r["new"] > 0 for r in rows),
        metal=sum(r["metal"] > 0 for r in rows),
        metal_unseen=sum(r["metal_unseen"] > 0 for r in rows),
        least_gap_mm=min(r["least_gap_mm"] for r in rows) if rows else None,
        files=len(manifest),
        unread=len(late),
        skipped=len(skipped),
    )
    out.write_text(
        json.dumps(dict(summary=s, files=manifest, rows=rows, skipped=skipped, late=late), indent=1)
    )
    print(json.dumps(s, indent=1))
    print(skipped[:5])
    print(round(time.time() - start, 1), "s")
