"""Prescribed lateral sweeps on a four-metre patch. Run with python -m hma.world.refinement."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import warp as wp

from hma.world.articulation import articulated_model
from hma.world.balance import _triangles
from hma.world.column import SIDE, spread
from hma.world.material import SAND
from hma.world.shell import Shell

_GRIDS = (0.1, 0.05, 0.025, 0.0125)
_PROFILE = np.linspace(-1.2, 1.2, 193)


def _trench(dx, n, offset, side):
    """Exact cell averages of a metre-wide trench between two parallel vertical walls."""
    axis = (np.arange(n) - (n - 1) / 2) * dx
    distance = (axis[:, None] - offset[0]) * side[0] + (axis - offset[1]) * side[1]
    a, b = sorted(dx * np.abs(side))
    x = 0.5 - np.abs(distance) + (a + b) / 2
    if a == 0:
        fraction = (x / b).clip(0, 1)
    else:
        edge = np.minimum(x, a + b - x).clip(0)
        lower = np.where(edge < a, edge**2 / (2 * a * b), (edge - a / 2) / b)
        fraction = np.where(x < (a + b) / 2, lower, 1 - lower)
    return -0.18 * fraction


def _faces(model):
    """Sample each cheek independently of the solver at about one point per 16 mmÃ‚Â²."""
    triangles = np.vstack([_triangles(model, model.geom(f"bucket_cheek_{k}")) for k in (1, 2)])
    a, b, c = triangles.transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    count = np.maximum(1, np.ceil(area / 0.004**2).astype(int))
    face = np.repeat(np.arange(len(area)), count)
    index = np.arange(len(face)) - (count.cumsum() - count)[face]
    u = np.sqrt((index + 0.5) / count[face])[:, None]
    v = ((index + 0.5) * (np.sqrt(5) - 1) / 2 % 1)[:, None]
    samples = (1 - u) * a[face] + u * ((1 - v) * b[face] + v * c[face])
    vertices = np.unique(triangles.reshape(-1, 3), axis=0)
    points = np.vstack([samples, vertices])
    weights = np.r_[area[face] / count[face], np.zeros(len(vertices))]
    order = points[:, 0].argsort()
    return points[order], weights[order]


def _surface(h, dx, xy):
    index = xy / dx + (len(h) - 1) / 2
    i, j = index.astype(int).T
    a, b = index.T - [i, j]
    left = (1 - b) * h[i, j] + b * h[i, j + 1]
    right = (1 - b) * h[i + 1, j] + b * h[i + 1, j + 1]
    return np.array([h[tuple(np.floor(index + 0.5).astype(int).T)], (1 - a) * left + a * right])


def _bed(dx, yaw):
    n = round(4 / dx)
    height = wp.zeros((1, n, n), dtype=float, device="cpu")
    compaction = wp.zeros_like(height)
    pose = wp.zeros((1, 2), dtype=wp.transform, device="cpu")
    velocity = wp.zeros((1, 2), dtype=wp.spatial_vector, device="cpu")
    wrench = wp.zeros_like(velocity)
    angle = np.deg2rad(yaw)
    forward = np.array([np.cos(angle), np.sin(angle)])
    return (height, compaction, pose, velocity, wrench), forward, angle


def draw(dx, *, offset=(0, 0), yaw=0, hz=256):
    """Check two level lip cuts against rectangular prisms, with no shell or slope flow."""
    from hma.world.cutting import Cutting

    cutter = Cutting(1, dx, 1 / hz, "cpu")
    bed, forward, angle = _bed(dx, yaw)
    height, _, pose, velocity, wrench = bed
    pitch = np.deg2rad(215)
    s, c = np.sin(angle / 2), np.cos(angle / 2)
    a, b = np.sin(pitch / 2), np.cos(pitch / 2)
    p = pose.numpy()[0, 1]
    p[3:] = [-s * a, c * a, s * b, c * b]

    def place(x, z, speed):
        p[:2] = offset + (x - 1.23 * np.sin(pitch)) * forward
        p[2] = z - 1.23 * np.cos(pitch)
        velocity.numpy()[0, 1, 3:5] = speed * forward
        cutter.apply(*bed)

    for previous, depth in ((0, 0.1), (0.1, 0.24)):
        if previous:
            place(-0.25, 0.3, 0)
            place(0.25, 0.3, 0)
        place(0.25, -depth, 0)
        before = cutter.inventory.numpy()[0, 1]
        work = peak_force = 0.0
        for step in range(1, hz // 2 + 1):
            place(0.25 - step / hz, -depth, -1)
            force = wrench.numpy()[0, 1, 3:].astype(float)
            force[2] += cutter.inventory.numpy()[0, 1] * 9.81
            peak_force = max(peak_force, np.linalg.norm(force))
            work += float(force[:2] @ forward) / hz
        load = float(cutter.inventory.numpy()[0, 1] - before)
        removed = -height.numpy().sum(dtype=float) * dx**2 * SAND.density
        expected = 0.85 * 0.5 * (depth - previous) * SAND.density
        rise = 0.4 * np.sin(pitch) - 0.68 * np.cos(pitch) - (depth - previous) / 2
        yield {
            "pass": "draw" if not previous else "deeper",
            "cell_mm": dx * 1000,
            "load_kg": load,
            "expected_kg": expected,
            "mass_error_kg": float(abs(removed - before - load)),
            "work_j": work,
            "lift_j": float(load * rise * 9.81),
            "peak_force_n": float(peak_force),
        }


def _cells(height, bed):
    """The bed and the width of its cells as the steel meets them."""
    h = height.numpy()[0]
    if bed.parts == 1:
        return h, bed.dx
    n = len(h)
    parts = spread(height, bed.subcells).reshape(n, n, SIDE, SIDE)
    return parts.swapaxes(1, 2).reshape(SIDE * n, SIDE * n), bed.dx / SIDE


def _energy(height, compaction, shell):
    """Gravitational energy of the contact cells and compaction, and what the steel has stored."""
    cells, width = _cells(height, shell.bed)
    side = len(cells) // len(compaction)
    packed = compaction.repeat(side, axis=0).repeat(side, axis=1).astype(float)
    weight = SAND.density * width**2 * 9.81 / 2
    raised = ((cells.astype(float) + 2 + packed) * (cells.astype(float) - 2)).sum() * weight
    return np.array([raised, shell.stored.numpy().sum(dtype=float)])


def _wall(height, bed, offset, side, wall_dx):
    """Integrate the known walls on contact cells, or give all grids the same stepped wall."""
    h = height.numpy()[0]
    n = len(h)
    width = bed.dx / bed.parts
    if wall_dx is None:
        wall_dx = width
    repeat = round(wall_dx / width)
    if repeat < 1 or abs(repeat * width - wall_dx) > 1e-8 or n * bed.parts % repeat:
        raise ValueError("The wall spacing must tile the contact grid")
    wall = _trench(wall_dx, n * bed.parts // repeat, offset, side)
    cells = wall.repeat(repeat, axis=0).repeat(repeat, axis=1)
    if bed.parts == 1:
        h[:] = cells
        return
    parts = cells.reshape(n, SIDE, n, SIDE).swapaxes(1, 2).reshape(n, n, -1)
    h[:] = parts.mean(axis=2)
    state = bed.subcells.numpy()[0, :n, :n]
    state[:, :, :-1] = parts
    state[:, :, -1] = h
    bed.uneven.numpy()[0] = (state[:, :, :-1] - h[:, :, None]).max()


def sweep(model, dx, *, trench=True, offset=(0, 0), yaw=0, hz=256, wall_dx=None):
    """Repeat the same 250 mm push, then reverse through the start to the opposite wall.

    No soil slides on any grid, so the walls stand until the steel moves them.
    """
    dt = 1 / hz
    shell = Shell(model, 1, dx, dt, "cpu")
    shell.bed.slides = 0
    bed, forward, angle = _bed(dx, yaw)
    height, _, pose, velocity, wrench = bed
    side = np.array([-forward[1], forward[0]])
    h = height.numpy()[0]
    if trench:
        _wall(height, shell.bed, offset, side, wall_dx)
    p = pose.numpy()[0, 1]
    p[2] = 0.65 if trench else 0.75
    s, c = np.sin(angle / 2), np.cos(angle / 2)
    p[3:] = np.array([s, -c, s, c]) / np.sqrt(2)
    points, weights = _faces(model)
    xy = points[:, 1:2] * side - points[:, 2:3] * forward
    z = p[2] + points[:, 0]
    section = offset - 0.425 * forward + _PROFILE[:, None] * side
    kg = SAND.density * dx**2
    for name, start, end in (("push", 0, 0.25), ("repeat", 0, 0.25), ("reverse", 0.25, -0.25)):
        direction = np.sign(end - start) * side
        velocity.numpy()[0, 1, 3:5] = direction
        initial = h.astype(float)
        before = _energy(height, bed[1].numpy()[0], shell)
        peak = np.zeros(2)
        step_at_peak = np.zeros(2, dtype=int)
        area = np.zeros(2)
        work = rise = unpaid = mass_error = peak_force = 0.0
        for step in range(round(abs(end - start) * hz)):
            p[:2] = offset + start * side + step * dt * direction
            wrench.zero_()
            shell.apply(*bed)
            force = wrench.numpy()[0, 1, 3:].astype(float)
            paid = -force[:2] @ direction * dt
            after = h.astype(float)
            energy = _energy(height, bed[1].numpy()[0], shell)
            lifted, stored = energy - before
            work += paid
            rise += lifted
            unpaid = max(unpaid, max(0, lifted + stored) - paid)
            mass_error = max(mass_error, abs((after - initial).sum()) * kg)
            peak_force = max(peak_force, np.linalg.norm(force))
            before = energy
            cells, width = _cells(height, shell.bed)
            stop = z.searchsorted(cells.max())
            sample = xy[:stop] + p[:2] + dt * direction
            depth = _surface(cells, width, sample) - z[:stop]
            current = depth.max(axis=1, initial=0)
            step_at_peak[current > peak] = step + 1
            peak = np.maximum(peak, current)
            area = np.maximum(area, (depth > 0.05) @ weights[:stop])
        yield {
            "pass": name,
            "cell_mm": dx * 1000,
            "moved_kg": float((initial - after).clip(0).sum() * kg),
            "mass_error_kg": float(mass_error),
            "work_j": float(work),
            "rise_j": float(rise),
            "unpaid_j": float(unpaid),
            "peak_force_n": float(peak_force),
            "nearest_mm": float(peak[0] * 1000),
            "interpolated_mm": float(peak[1] * 1000),
            "nearest_step": int(step_at_peak[0]),
            "interpolated_step": int(step_at_peak[1]),
            "nearest_over_50_cm2": float(area[0] * 1e4),
            "interpolated_over_50_cm2": float(area[1] * 1e4),
            "profile": _surface(h, dx, section)[1],
        }


def _compare(row, fine):
    result = row.copy()
    failures = []
    if "profile" in row:
        error = result.pop("profile") - fine["profile"]
        result["profile_rmse_mm"] = float(np.sqrt(np.mean(error**2)) * 1000)
        result["profile_max_mm"] = float(np.max(np.abs(error)) * 1000)
        if row["interpolated_mm"] > 50:
            failures.append("interpolated overlap")
        if row["unpaid_j"] > 1e-5:
            failures.append("unpaid lift")
        mass = "moved_kg"
    else:
        if abs(row["load_kg"] - row["expected_kg"]) > 0.1 * row["expected_kg"]:
            failures.append("prism mass")
        if row["work_j"] + 1e-5 < row["lift_j"]:
            failures.append("unpaid lift")
        mass = "load_kg"
    if row["mass_error_kg"] > max(0.1, 0.001 * row[mass]):
        failures.append("mass balance")
    for key, limit in ((mass, 0.1), ("work_j", 0.1), ("peak_force_n", 0.2)):
        if abs(row[key] - fine[key]) > limit * fine[key]:
            failures.append(key)
    return result, failures


def qualify(hz=256):
    """Report each comparison against the same 12.5 mm path, including coarse failures."""
    if hz not in (256, 512, 1024):
        raise ValueError("Expected 256, 512 or 1024 Hz")
    model = articulated_model(tracks=True, soil_dx=0.025)
    rows, failures = [], []
    for case, offset, yaw in (
        ("flat", (0, 0), 0),
        ("wall", (0, 0), 0),
        ("translated", (0.017, -0.009), 0),
        ("rotated", (0.017, -0.009), 30),
        ("diagonal", (0.006, 0.018), 45),
    ):
        for dx in reversed(_GRIDS):
            args = dict(offset=offset, yaw=yaw, hz=hz)
            measured = list(sweep(model, dx, trench=case != "flat", **args))
            if case != "flat":
                measured.extend(draw(dx, **args))
            if dx == _GRIDS[-1]:
                reference = measured
            for row, fine in zip(measured, reference, strict=True):
                result, flags = _compare(row, fine)
                rows.append({"case": case, **args, **result})
                label = f"{case} {row['pass']} at {row['cell_mm']:g} mm"
                failures.extend(f"{label} failed {flag}" for flag in flags)
    for offset in ((0.017, -0.009), (0.017, -0.022)):
        for dx in (0.1, 0.05):
            args = dict(offset=offset, hz=hz, wall_dx=dx)
            fine = next(sweep(model, _GRIDS[-1], **args))
            coarse = next(sweep(model, dx, **args))
            result, flags = _compare(coarse, fine)
            reference, checks = _compare(fine, fine)
            rows.append({"case": "stepped", **args, **result, "reference": reference})
            label = f"stepped push at {dx * 1000:g} mm, y={offset[1]:g} m"
            failures.extend(f"{label} failed {flag}" for flag in flags)
            failures.extend(f"{label} reference failed {flag}" for flag in checks)
    return {"hz": hz, "rows": rows, "failures": failures}


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        report = qualify()
    print(json.dumps(report, allow_nan=False, indent=2))
