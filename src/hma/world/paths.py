"""Drive the bucket along one fixed path at several cell sizes and timesteps.
Run with python -m hma.world.paths. The machine, tracks and controller are absent.
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from itertools import product

import numpy as np
import warp as wp

from hma.machine.kinematics import BUCKET_LENGTH
from hma.world.articulation import articulated_model
from hma.world.balance import PAYLOAD_CENTRE
from hma.world.material import SAND, SOILS
from hma.world.recording import provenance

SETTINGS = (
    (0.0125, 1024),
    (0.025, 1024),
    (0.025, 512),
    (0.025, 256),
    (0.05, 1024),
    (0.05, 256),
    (0.1, 256),
)
PLACES = {"aligned": ((0, 0), 0), "turned": ((0.017, -0.009), 30)}
LIMITS = dict(cut_kg=0.1, held_kg=0.1, raised_kg=0.1, lip_j=0.1, steel_j=0.1, peak_n=0.2)
_BLOCK = 0.1
_START = (2.0, 0, 0.1, 115)
_PULL = (
    ("entry", 2.0, 0.6, 0, -0.1, 115),
    ("turn", 1.0, 0.2, 0, -0.1, 122),
    ("carry", 2.0, -1.4, 0, -0.1, 122),
)
_CURL = ("curl", 1.5, -2.0, 0, 0.35, 155)

PATHS = {
    "load": (
        _START,
        *_PULL,
        _CURL,
        ("lift", 1.5, -2.0, 0, 1.4, 167),
        ("dump", 2.5, -1.4, 0, 1.4, 90),
        ("settle", 1.0, -1.4, 0, 1.4, 90),
    ),
    "push": (
        _START,
        *_PULL,
        ("push", 0.75, -1.4, 0.25, -0.1, 122),
        ("back", 0.75, -1.4, 0, -0.1, 122),
        _CURL,
    ),
    "loosen": (
        (2.0, 0, 0.1, 108),
        ("loosen", 2.0, 0.6, 0, -0.1, 108),
        ("drag", 2.0, -1.4, 0, -0.1, 108),
        ("clear", 1.0, -1.6, 0, 0.4, 108),
        ("return", 2.5, 2.0, 0, 0.4, 115),
        ("again", 2.0, 0.6, 0, -0.16, 115),
        ("turn", 1.0, 0.2, 0, -0.16, 122),
        ("follow", 2.0, -1.4, 0, -0.16, 122),
        _CURL,
    ),
}


def _hermite(times, knots, tangents, t):
    i = (times.searchsorted(t, side="right") - 1).clip(0, len(times) - 2)
    h = np.diff(times)[i][:, None]
    u = (t - times[i])[:, None] / h
    return (
        (1 + 2 * u) * (1 - u) ** 2 * knots[i]
        + u * (1 - u) ** 2 * h * tangents[i]
        + u**2 * (3 - 2 * u) * knots[i + 1]
        + u**2 * (u - 1) * h * tangents[i + 1]
    )


def _tangents(times, knots):
    """Harmonic means never overshoot, so a level stretch between two knots stays level."""
    secant = np.diff(knots, axis=0) / np.diff(times)[:, None]
    a, b = secant[:-1], secant[1:]
    result = np.zeros_like(knots)
    np.divide(2 * a * b, a + b, out=result[1:-1], where=a * b > 0)
    return result


def written(name, hz, *, offset=(0, 0), yaw=0):
    """Bucket pose at every physics step of a written path, and the last step of each stage."""
    first, *stages = PATHS[name]
    knots = np.array([first, *(row[2:] for row in stages)], dtype=float)
    times = np.r_[0, np.cumsum([row[1] for row in stages])]
    ends = [round(t * hz) for t in times[1:]]
    x, y, z, pitch = _hermite(times, knots, _tangents(times, knots), np.arange(ends[-1] + 1) / hz).T
    pitch, turn = np.radians(pitch + 90), np.radians(yaw)
    x -= BUCKET_LENGTH * np.sin(pitch)
    s, c, a, b = np.sin(turn / 2), np.cos(turn / 2), np.sin(pitch / 2), np.cos(pitch / 2)
    pose = np.stack(
        [
            offset[0] + np.cos(turn) * x - np.sin(turn) * y,
            offset[1] + np.sin(turn) * x + np.cos(turn) * y,
            z - BUCKET_LENGTH * np.cos(pitch),
            *(-s * a, c * a, s * b, c * b),
        ],
        axis=1,
    )
    return pose, [(row[0], end) for row, end in zip(stages, ends, strict=True)]


def _frames(path):
    """Bucket pose, its rate of change, cut and held soil in each frame up to the last dump."""
    import mujoco as mj

    from hma.world.dig import Dig

    dig = Dig(replay=path)
    d, stages = dig.data, dig._stages
    count = len(stages) - stages[::-1].index("Dump 2")
    body = dig.model.body("bucket").id
    pose, rate, speed = np.empty((count + 1, 7)), np.empty((count + 1, 7)), np.empty(6)
    soil = np.empty((count + 1, 2))
    for i in range(count + 1):
        if i:
            dig.step()
        mj.mj_objectVelocity(dig.model, d, mj.mjtObj.mjOBJ_XBODY, body, speed, 0)
        w, x, y, z = d.xquat[body]
        pose[i] = *d.xpos[body], x, y, z, w
        rate[i] = *speed[3:], *_spin(speed[:3], pose[i, 3:])
        if i and pose[i, 3:] @ pose[i - 1, 3:] < 0:
            pose[i, 3:] *= -1
            rate[i, 3:] *= -1
        soil[i] = dig.inventory[:2]
    ends = [(s, i + 1) for i, s in enumerate(stages[:count]) if stages[i + 1] != s]
    return pose, rate, soil, ends, (dig._dx, dig.hz, dig.material)


def recorded(path, hz):
    """Bucket pose along a recorded dig until its last load is dumped, joined between frames."""
    from hma.world.dig import FPS

    pose, rate, _, ends, _ = _frames(path)
    count = len(pose) - 1
    pose = _hermite(np.arange(count + 1) / FPS, pose, rate, np.arange(count * hz // FPS + 1) / hz)
    pose[:, 3:] /= np.linalg.norm(pose[:, 3:], axis=1)[:, None]
    return pose, [(stage, i * hz // FPS) for stage, i in ends]


def _from_line(points, line):
    """Distance of each point from a line joining many points."""
    a, step = line[:-1], np.diff(line, axis=0)
    away = points[:, None] - a
    along = (away * step).sum(axis=2) / np.maximum((step**2).sum(axis=1), 1e-12)
    return np.linalg.norm(away - along.clip(0, 1)[:, :, None] * step, axis=2).min(axis=1)


def commanded(paths):
    """What the machines themselves cut, and how far each lip was from the first machine's lip at
    the same time, and from the nearest point that lip passed within a second of the stage.
    """
    from hma.world.dig import FPS

    result, first = [], None
    for path in paths:
        pose, _, soil, ends, (dx, hz, material) = _frames(path)
        lip = pose[:, :3] + [_turned(p[3:], np.array([0, 0, BUCKET_LENGTH])) for p in pose]
        first = lip if first is None else first
        rows, start = [], 0
        for stage, end in ends:
            cut, held = soil[end].tolist()
            a, b = lip[start : end + 1], first[start : end + 1]
            near = first[max(0, start - FPS) : end + FPS]
            row = {"stage": stage, "cut_kg": cut, "held_kg": held}
            row["lip_gap_mm"] = float(np.linalg.norm(a - b, axis=1).max() * 1000)
            row["path_gap_mm"] = float(_from_line(a, near).max() * 1000)
            rows.append(row)
            start = end
        setting = {"material": material, "cell_mm": dx * 1000, "hz": hz}
        result.append({"path": path, **setting, "rows": rows})
    return result


def _spin(omega, q):
    return np.r_[0.5 * (q[3] * omega + np.cross(omega, q[:3])), -0.5 * omega @ q[:3]]


def twists(pose, hz):
    """Angular then linear velocity over the step that reached each pose, as the solver has it."""
    q = pose[:, 3:]
    before, after = q[:-1], q[1:] * np.sign((q[:-1] * q[1:]).sum(axis=1))[:, None]
    vector = before[:, 3:] * after[:, :3] - after[:, 3:] * before[:, :3]
    vector -= np.cross(after[:, :3], before[:, :3])
    norm = np.linalg.norm(vector, axis=1)
    angle = 2 * np.arctan2(norm, (before * after).sum(axis=1))
    scale = np.divide(angle, norm, out=np.full_like(norm, 2), where=norm > 0)
    result = np.zeros((len(pose), 6))
    result[1:, :3] = hz * scale[:, None] * vector
    result[1:, 3:] = hz * np.diff(pose[:, :3], axis=0)
    return result


class Bed:
    """Level soil and the bucket's soil kernels, applied in the order Terrain applies them."""

    def __init__(self, model, dx, hz, *, size=6.4, device="cpu", soil=SAND):
        from hma.world.avalanche import _DIFFUSIVITY, _UNITS, Avalanche
        from hma.world.cutting import Cutting
        from hma.world.payload import Payload
        from hma.world.shell import Shell

        self.dx, self.hz, self.soil = dx, hz, soil
        n, dt = round(size / dx), 1 / hz
        self.height = wp.zeros((1, n, n), dtype=float, device=device)
        self.compaction = wp.zeros_like(self.height)
        self.pose = wp.zeros((1, 2), dtype=wp.transform, device=device)
        self.velocity = wp.zeros((1, 2), dtype=wp.spatial_vector, device=device)
        self.wrench = wp.zeros_like(self.velocity)
        self.tool = Cutting(1, dx, dt, device, soil)
        self.shell = Shell(model, 1, dx, dt, device, soil, self.tool)
        self.payload = Payload(1, dt, device)
        points = self.shell.steel.points.numpy()
        bounds = points.min(axis=0), points.max(axis=0)
        zone = self.shell.bed.zone
        self.slopes = Avalanche(1, dx, dt, device, soil, bounds, zone, self.tool)
        if dx < 0.025:
            rate = _DIFFUSIVITY * dt / (2 * dx**2)
            if rate > 1 / 8:
                raise ValueError("Slopes on this grid need more steps per second")
            self.slopes.period, self.slopes._slope.rate = 1, rate * _UNITS

    def step(self, pose, twist):
        """Return the lip reaction including the load, the steel reaction and the load in kg."""
        self.pose.assign(np.array([[[0, 0, 9, 0, 0, 0, 1], pose]], dtype=np.float32))
        self.velocity.assign(np.array([[np.zeros(6), twist]], dtype=np.float32))
        self.wrench.zero_()
        args = self.height, self.compaction, self.pose, self.velocity, self.wrench
        self.tool.aim(self.pose, self.velocity)
        self.slopes.tick()
        self.tool.cut(*args)
        lip = self.wrench.numpy()[0, 1].astype(float)
        load = self.tool.inventory.numpy()[0, 1]
        self.shell.apply(*args)
        steel = self.wrench.numpy()[0, 1] - lip
        self.payload.apply(
            self.pose, self.velocity, self.tool.inventory, self.wrench, flight=self.tool._flight
        )
        self.slopes.steel(self.height, self.pose, self.shell.steel)
        self.slopes.relax(self.height, self.compaction, self.pose)
        return lip, steel, load

    def blocks(self):
        """Mean change in soil on 100 mm squares, so every grid reports the same areas."""
        field = self.height.numpy()[0].astype(float) + self.compaction.numpy()[0]
        k = round(_BLOCK / self.dx)
        n = len(field) // k
        return field.reshape(n, k, n, k).mean(axis=(1, 3))


def follow(bed, pose, ends):
    """Measure each stage of a path, and the soil cut and held 32 times a second."""
    hz, kg = bed.hz, bed.soil.density * _BLOCK**2
    names = {step: name for name, step in ends}
    rows, trace = [], []
    work, peak = np.zeros(2), 0.0
    for step, (p, twist) in enumerate(zip(pose, twists(pose, hz), strict=True)):
        lip, steel, load = bed.step(p, twist)
        arm = _turned(p[3:], np.array(PAYLOAD_CENTRE))
        weight = np.array([0, 0, -9.81 * load])
        lip -= np.r_[np.cross(arm, weight), weight]
        work -= np.array([lip @ twist, steel @ twist]) / hz
        peak = max(peak, float(np.linalg.norm(lip[3:] + steel[3:])))
        inventory = bed.tool.inventory.numpy()[0].tolist()
        if step % (hz // 32) == 0:
            trace.append(inventory[:2])
        if step not in names:
            continue
        bed.tool.check()
        cut, held, spilled, released = inventory
        air = float(bed.tool.airborne.numpy()[0])
        ground = bed.blocks()
        rows.append(
            {
                "stage": names[step],
                "cut_kg": cut,
                "held_kg": held,
                "spilled_kg": spilled,
                "released_kg": released,
                "raised_kg": float(ground.clip(0).sum() * kg),
                "ridge_mm": float(ground.max() * 1000),
                "lip_j": float(work[0]),
                "steel_j": float(work[1]),
                "peak_n": peak,
                "mass_error_kg": abs(float(ground.sum() * kg) + held + air),
                "ground": ground,
            }
        )
        work, peak = np.zeros(2), 0.0
    return rows, np.array(trace)


def _turned(q, v):
    return v + 2 * np.cross(q[:3], np.cross(q[:3], v) + q[3] * v)


def compare(case, fine):
    """Difference from the finest run as a share of its value in that stage, or of a quarter of
    its largest value on the path if that is more, so an idle stage cannot divide by nothing.
    """
    (rows, trace), (reference, fine_trace) = case, fine
    result, failures = [], []
    most = {key: max(abs(r[key]) for r in reference) for key in LIMITS}
    gaps = dict(zip(("cut_kg", "held_kg"), np.abs(trace - fine_trace).max(axis=0), strict=True))
    failures += [f"{key} timing" for key, gap in gaps.items() if gap > LIMITS[key] * most[key]]
    for row, other in zip(rows, reference, strict=True):
        row = dict(row)
        ground = row.pop("ground")
        change = ground - other["ground"]
        worked = (ground != 0) | (other["ground"] != 0)
        rms = np.sqrt((change**2).sum() / max(worked.sum(), 1))
        row["ground_rms_mm"] = float(rms * 1000)
        row["ground_max_mm"] = float(np.abs(change).max() * 1000)
        row["difference"] = {}
        for key, limit in LIMITS.items():
            scale = max(abs(other[key]), most[key] / 4)
            row["difference"][key] = (row[key] - other[key]) / scale if scale else 0.0
            if abs(row["difference"][key]) > limit:
                failures.append(f"{row['stage']} {key}")
        if row["mass_error_kg"] > max(0.1, 0.001 * row["cut_kg"]):
            failures.append(f"{row['stage']} mass balance")
        result.append(row)
    return {"rows": result, "cut_gap_kg": gaps["cut_kg"], "held_gap_kg": gaps["held_kg"]}, failures


def control(machine, rows):
    """A path followed at its own setting must return that machine's own loads within 1%."""
    return [
        f"{ours['stage']} {key} differs from the machine"
        for key in ("cut_kg", "held_kg")
        for own, ours in zip(machine["rows"], rows, strict=True)
        if abs(ours[key] - own[key]) > 0.01 * max(row[key] for row in machine["rows"])
    ]


def _measure(case):
    source, place, material, (dx, hz), device = case
    soil = SOILS[material]
    with redirect_stdout(sys.stderr):
        model = articulated_model(tracks=True, soil_dx=0.025)
        if place is None:
            bed, path = Bed(model, dx, hz, size=20, device=device, soil=soil), recorded(source, hz)
        else:
            offset, yaw = PLACES[place]
            bed = Bed(model, dx, hz, device=device, soil=soil)
            path = written(source, hz, offset=offset, yaw=yaw)
        return follow(bed, *path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", nargs="+", default=[], help="follow recorded digs instead")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--material", choices=SOILS, help="soil for written paths, sand if omitted")
    parser.add_argument("--jobs", type=int, default=1, help="cases to run at once")
    args = parser.parse_args()
    if args.recording and args.material:
        parser.error("a recorded dig keeps its own material")
    with redirect_stdout(sys.stderr), ProcessPoolExecutor(args.jobs) as pool:
        machines, settings = commanded(args.recording), SETTINGS[1:] if args.recording else SETTINGS
        own = {m["path"]: (m["cell_mm"] / 1000, m["hz"]) for m in machines}
        settings += tuple(sorted({*own.values()} - {*settings}))
        sources = [(m["path"], None, m["material"]) for m in machines]
        sources = sources or [(*s, args.material or "sand") for s in product(PATHS, PLACES)]
        cases = [(*s, setting, args.device) for setting, s in product(settings, sources)]
        measured = dict(zip(cases, pool.map(_measure, cases), strict=True))
    report, failures = [], []
    for case in cases:
        *path, (dx, hz), device = case
        source, place, material = path
        result, flags = compare(measured[case], measured[*path, settings[0], device])
        setting = {"material": material, "cell_mm": dx * 1000, "hz": hz}
        report.append({"path": source, "place": place, **setting, **result})
        failures += [f"{source} {place or ''} at {dx * 1000:g} mm, {hz} Hz: {f}" for f in flags]
    for m in machines:
        rows, _ = measured[m["path"], None, m["material"], own[m["path"]], args.device]
        failures += [f"{m['path']} followed at its own setting: {f}" for f in control(m, rows)]
    identity = provenance(args.device)
    report = {**identity, "commanded": machines, "cases": report, "failures": failures}
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
