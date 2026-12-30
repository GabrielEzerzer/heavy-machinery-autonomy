"""Split the force on the bucket's steel into its terms on one recorded path, and find where cell sizes part.

    python bearing_split.py run OUT.npz RECORDING.npz DX HZ LAST_STAGE STEP[,STEP...]
    python bearing_split.py from OUT.npz STATES.npz STEP RECORDING.npz DX HZ LAST_STAGE
    python bearing_split.py swap OUT.json FINE.npz COARSE.npz STEP

run keeps every term at every physics step, and the soil and contact state before and after each named STEP. from starts
after STEP on the soil saved there, with whole cells averaged to a larger DX so no mass is lost, the same load and the
same stored contact energy. What the cutter keeps inside a cell is cleared, so run it at the saved DX too to see what
that alone does. swap evaluates one step on either surface with either cell size, and on the fine surface averaged over the
coarse cells, which separates the averaging from the wider contact patch.

The terms are worked out again for every steel sample from the soil it met. They must add up to what the simulator
applied, or the run fails. spring is stiffness times the soil displaced under down-facing steel. damping is the rest of
the bearing. raising is the force charged for lifting soil.
"""

import json
import sys

import numpy as np
import warp as wp

from hma.world import paths
from hma.world import shell as S
from hma.world.articulation import articulated_model
from hma.world.material import SOILS
from hma.world.recording import provenance

TERMS = ("spring", "damping", "breakout", "cover", "drag_x", "drag_y", "shear_x", "shear_y", "area", "volume")
_K = len(TERMS)
wp.set_module_options({"enable_backward": False})


@wp.kernel
def _split(
    bed: S._Bed,
    pose: wp.array2d(dtype=wp.transform),
    velocity: wp.array2d(dtype=wp.spatial_vector),
    out: wp.array2d(dtype=float),
):
    k = wp.tid()
    m = S._motion(bed, pose, velocity, 0)
    n = bed.height.shape[1]
    r = wp.transform_vector(m.bucket, bed.points[k])
    energy = bed.stored[0, k]
    if wp.transform_get_translation(m.bucket)[2] + r[2] >= m.upper:
        return
    speed = wp.spatial_bottom(m.twist) + wp.cross(wp.spatial_top(m.twist), r)
    at = S._place(bed, m, r, speed)
    if S._clear_of(bed, m, at, 0):
        return
    x = wp.clamp(at[0], 0.0, float(n - 1))
    y = wp.clamp(at[1], 0.0, float(n - 1))
    floor = wp.max(-S._DEPTH, at[2])
    left = int(wp.floor(x - 0.5 * (m.width - 1.0)))
    back = int(wp.floor(y - 0.5 * (m.width - 1.0)))
    horizontal = wp.vec3(speed[0], speed[1], 0.0)
    tooth = bed.points[k][2] >= S.BUCKET_LENGTH - S._TOOTH
    drawing = wp.dot(horizontal, m.forward) * wp.dot(m.mouth, m.forward) > 0.0
    push = horizontal
    if tooth or (drawing and at[2] >= m.lip[2] + bed.points[k][1] * m.span[2]):
        push = wp.dot(horizontal, m.across) * m.across
    sliding = push if tooth and drawing else horizontal
    limit = S._DAMPING * wp.length(sliding)
    patch = wp.vec4()
    for dc in range(m.size):
        col = back + dc
        wy = S._cover(col, y, m.width)
        if wy <= 0.0 or col < 0 or col >= n:
            continue
        for dr in range(m.size):
            row = left + dr
            wx = S._cover(row, x, m.width)
            if wx <= 0.0 or row < 0 or row >= n:
                continue
            patch += (wx * wy) * S._patch(bed.height[0, row, col], floor, bed.stiffness, limit)
    patch = patch / (m.width * m.width)
    if patch[1] <= 0.0:
        return
    depth = patch[0] / patch[1]
    steel = wp.transform_vector(m.bucket, bed.areas[k])
    area = steel * patch[1]
    down = wp.max(0.0, -area[2])
    dz = bed.dt * speed[2]
    remaining = wp.max(0.0, depth - dz)
    load = down * wp.max(0.0, bed.stiffness * remaining - S._DAMPING * speed[2])
    if dz > 0.0:
        load = wp.min(load, wp.min(energy / dz, down * bed.stiffness * wp.min(remaining, bed.elastic)))
    breakout = (wp.max(0.0, area[2]) * bed.cohesion + down * bed.adhesion) * wp.clamp(speed[2] / 0.05, 0.0, 1.0)
    cover = wp.where(dz >= 0.0, wp.max(0.0, area[2]) * bed.weight * depth, 0.0)
    shear = (bed.friction * load / wp.max(0.05, wp.length(horizontal))) * horizontal
    direction = sliding / wp.max(0.01, wp.length(sliding))
    drag = patch[3] * wp.max(0.0, wp.dot(steel, direction)) * direction
    spring = down * bed.stiffness * remaining
    out[k, 0] = spring
    out[k, 1] = load - spring
    out[k, 2] = -breakout
    out[k, 3] = -cover
    out[k, 4] = -drag[0]
    out[k, 5] = -drag[1]
    out[k, 6] = -shear[0]
    out[k, 7] = -shear[1]
    out[k, 8] = down
    out[k, 9] = down * remaining


def parts(model, dx):
    """The bucket piece each steel sample belongs to."""
    whole, names, labels = S._triangles, [], []
    ids = [
        i
        for i in np.flatnonzero(model.geom_bodyid == model.body("bucket").id)
        if model.geom(i).name.startswith(tuple("bucket_" + p for p in ("shell", "runner", "cheek", "rim", "blade", "cutter", "adapter", "tooth")))
    ]
    faces = list(whole(model))
    if len(faces) != len(ids):
        raise SystemExit("the bucket's pieces do not match")
    for i, face in zip(ids, faces, strict=True):
        S._triangles = lambda model, face=face: [face]
        name = model.geom(i).name.split("_")[1]
        names += [name] if name not in names else []
        labels += [names.index(name)] * len(S._samples(model, min(dx / 2, S._YIELD_DEPTH / 3))[0])
    S._triangles = whole
    return names, np.array(labels)


class Split:
    """A path bed that also works out every term of the steel's force."""

    def __init__(self, dx, hz, material):
        model = articulated_model(tracks=True, soil_dx=0.025)
        self.bed = bed = paths.Bed(model, dx, hz, size=20, device="cpu", soil=SOILS[material])
        self.names, self.part = parts(model, dx)
        count = bed.shell.stored.shape[1]
        if len(self.part) != count:
            raise SystemExit("the samples do not match")
        self.height, self.compaction = wp.zeros_like(bed.height), wp.zeros_like(bed.height)
        self.stored, self.out = wp.zeros_like(bed.shell.stored), wp.zeros((count, _K), dtype=float, device="cpu")
        self.apply, bed.shell.apply = bed.shell.apply, self._watch
        self.worst = 0.0

    def _watch(self, height, compaction, pose, velocity, wrench):
        shell = self.bed.shell
        for kept, now in ((self.height, height), (self.compaction, compaction), (self.stored, shell.stored)):
            wp.copy(kept, now)
        before = wrench.numpy()[0, 1].astype(float)
        self.apply(height, compaction, pose, velocity, wrench)
        self.total = (wrench.numpy()[0, 1] - before)[3:]
        self.out.zero_()
        touching = shell.bed.active.numpy()[0] == 1
        partial = shell.partial.numpy()[0].astype(float).sum(axis=0)[3:] if touching else np.zeros(3)
        if touching:
            stored = shell.bed.stored
            shell.bed.height, shell.bed.stored = self.height, self.stored
            wp.launch(_split, len(self.part), [shell.bed, pose, velocity, self.out], device="cpu")
            shell.bed.height, shell.bed.stored = height, stored
        out = self.out.numpy().astype(float)
        self.terms = np.stack([np.bincount(self.part, out[:, k], len(self.names)) for k in range(_K)], axis=1)
        t = self.terms.sum(axis=0)
        self.raising = self.total - partial
        gap = np.abs([t[4] + t[6], t[5] + t[7], t[:4].sum()] - partial).max()
        self.worst = max(self.worst, gap)
        if gap > 0.5 + 1e-4 * np.abs(partial).max():
            raise SystemExit(f"terms miss the simulator's force by {gap:.3f} N of {partial}")

    def step(self, pose, twist):
        lip, _, load = self.bed.step(pose, twist)
        return np.r_[lip[3:] + [0, 0, 9.81 * load], self.total, self.raising, load, self.terms.ravel()]

    def ground(self):
        bed = self.bed
        return dict(height=bed.height.numpy()[0], compaction=bed.compaction.numpy()[0], stored=bed.shell.stored.numpy()[0], inventory=bed.tool.inventory.numpy()[0], clock=bed.slopes.clock.numpy())

    def put(self, ground):
        bed = self.bed
        bed.height.assign(resize(ground["height"], bed.height.shape[1])[None])
        bed.compaction.assign(resize(ground["compaction"], bed.height.shape[1])[None])
        bed.shell.stored.assign(ground["stored"][None])
        bed.shell.reset(np.zeros(1, bool))


def resize(field, n):
    """The same soil on another grid: means of whole cells, or each cell repeated."""
    k = len(field)
    if n >= k:
        return field.repeat(n // k, axis=0).repeat(n // k, axis=1)
    return field.astype(float).reshape(n, k // n, n, k // n).mean(axis=(1, 3)).astype(np.float32)


def path(recording, hz, last):
    material = paths._frames(recording)[4][2]
    pose, ends = paths.recorded(recording, hz)
    many = next(step for name, step in ends if name == last) + 1
    return material, pose[:many], paths.twists(pose, hz)[:many], ends


def save(out, split, rows, first, pose, ends, dx, hz, states):
    split.bed.tool.check()
    np.savez_compressed(out, rows=rows, first=first, pose=pose, ends=json.dumps(ends), dx=dx, hz=hz, parts=split.names, terms=TERMS, worst=split.worst, source=json.dumps(provenance("cpu"), default=str), **states)
    print(f"terms match the simulator's force within {split.worst:.3f} N at all {len(rows)} steps")


def run(out, recording, dx, hz, last, steps):
    dx, hz, steps = float(dx), int(hz), {int(s) for s in steps.split(",")}
    material, pose, twist, ends = path(recording, hz, last)
    split, rows, states = Split(dx, hz, material), [], {}
    for i in range(len(pose)):
        rows.append(split.step(pose[i], twist[i]))
        if i in steps:
            met = dict(height=split.height.numpy()[0], compaction=split.compaction.numpy()[0], stored=split.stored.numpy()[0], samples=split.out.numpy())
            states |= {f"met_{i}_{k}": v.copy() for k, v in met.items()}
            states |= {f"left_{i}_{k}": v.copy() for k, v in split.ground().items()}
    save(out, split, np.array(rows), 0, pose, ends, dx, hz, states)


def start(out, states, step, recording, dx, hz, last):
    dx, hz, step = float(dx), int(hz), int(step)
    material, pose, twist, ends = path(recording, hz, last)
    saved, split = np.load(states), Split(dx, hz, material)
    ground = {k: saved[f"left_{step}_{k}"] for k in ("height", "compaction", "stored", "inventory", "clock")}
    split.put(ground)
    bed = split.bed
    bed.tool.inventory.assign(ground["inventory"][None])
    bed.tool._previous.assign(pose[step][None].astype(np.float32))
    bed.slopes.clock.assign(ground["clock"])
    cell = [((g["height"].astype(float) + g["compaction"]).sum() * d**2) * SOILS[material].density for g, d in ((ground, float(saved["dx"])), ({k: getattr(bed, k).numpy()[0] for k in ("height", "compaction")}, dx))]
    print(f"soil above the bed's floor level changed by {cell[1] - cell[0]:.6f} kg on the new grid")
    rows = [split.step(pose[i], twist[i]) for i in range(step + 1, len(pose))]
    save(out, split, np.array(rows), step + 1, pose, ends, dx, hz, {})


def swap(out, fine, coarse, step):
    data, step, result = [np.load(p) for p in (fine, coarse)], int(step), []
    if not np.array_equal(data[0]["pose"], data[1]["pose"]) or data[0]["hz"] != data[1]["hz"]:
        raise SystemExit("the paths or rates differ")
    pose, hz = data[0]["pose"], int(data[0]["hz"])
    twist = paths.twists(pose, hz)[step]
    soils = [(float(d["dx"]) * 1e3, {k: d[f"met_{step}_{k}"] for k in ("height", "compaction")}) for d in data]
    few, many = (len(soils[i][1]["height"]) for i in (1, 0))
    soils.insert(1, (f"{soils[0][0]:g} averaged over the coarse cells", {k: resize(resize(v, few), many) for k, v in soils[0][1].items()}))
    for name, ground in soils:
        for energy in data:
            for grid in data:
                split = Split(float(grid["dx"]), hz, "sand")
                split.put(ground | dict(stored=energy[f"met_{step}_stored"]))
                bed = split.bed
                bed.pose.assign(np.array([[[0, 0, 9, 0, 0, 0, 1], pose[step]]], dtype=np.float32))
                bed.velocity.assign(np.array([[np.zeros(6), twist]], dtype=np.float32))
                bed.wrench.zero_()
                bed.shell.apply(bed.height, bed.compaction, bed.pose, bed.velocity, bed.wrench)
                t = split.terms.sum(axis=0)
                row = dict(surface_from_mm=name, stored_from_mm=float(energy["dx"]) * 1e3, contact_mm=float(grid["dx"]) * 1e3, up_n=float(split.total[2]))
                result.append(row | {k: float(v) for k, v in zip(TERMS, t, strict=True)})
                print(json.dumps(result[-1]))
    with open(out, "x", encoding="utf-8") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    {"run": run, "from": start, "swap": swap}[sys.argv[1]](*sys.argv[2:])
