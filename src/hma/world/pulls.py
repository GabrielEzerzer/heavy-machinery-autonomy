"""Drive the bucket along fixed paths through the coupled soil, so only the grid or step varies.
Run with python -m hma.world.pulls. The machine, tracks and controller are absent.
"""

import argparse
import json
import sys
from contextlib import redirect_stdout

import numpy as np
import warp as wp

from hma.machine.kinematics import BUCKET_LENGTH
from hma.world.articulation import articulated_model
from hma.world.material import SAND, SOILS

_SIZE = 6.4
_BLOCK = 0.1
_START = (1.9, 0.0, 0.15, 100)


def _draw(floor, pitch=124):
    """Enter with the heel clear of the ground, then pull level."""
    return (
        ("entry", 1.5, 1.05, 0, floor, 102),
        ("turn", 0.75, 0.75, 0, floor, pitch),
        ("carry", 2.25, -0.6, 0, floor, pitch),
    )


PATHS = {
    "load": (
        _START,
        *_draw(-0.16),
        ("curl", 1.5, -1.2, 0, 0.35, 155),
        ("lift", 1.5, -1.2, 0, 1.4, 167),
        ("dump", 2.5, -0.6, 0, 1.4, 90),
        ("settle", 1.0, -0.6, 0, 1.4, 90),
    ),
    "push": (
        _START,
        *_draw(-0.16),
        ("push", 0.75, -0.6, 0.25, -0.16, 124),
        ("back", 0.75, -0.6, 0, -0.16, 124),
        ("lift", 1.5, -1.2, 0, 0.6, 155),
    ),
    "loosen": (
        _START,
        *_draw(-0.12, 105),
        ("clear", 1, -0.75, 0, 0.4, 105),
        ("return", 2, *_START),
        ("again", 1.5, 1.05, 0, -0.2, 102),
        ("close", 0.75, 0.75, 0, -0.2, 124),
        ("follow", 2.25, -0.6, 0, -0.2, 124),
        ("lift", 1.5, -1.2, 0, 0.6, 155),
    ),
}


def _slopes(knots, times):
    """Tangents that never overshoot, so a level stretch between two knots stays level."""
    step = np.diff(times)[:, None]
    secant = np.diff(knots, axis=0) / step
    a, b = secant[:-1], secant[1:]
    inner = np.zeros_like(a)
    np.divide(2 * a * b, a + b, out=inner, where=a * b > 0)
    return np.vstack([np.zeros(knots.shape[1]), inner, np.zeros(knots.shape[1])])


def sample(path, hz):
    """Lip x, y, z and pitch at every physics step from time zero, and the step ending each stage."""
    first, *stages = path
    knots = np.array([first, *(row[2:] for row in stages)], dtype=float)
    times = np.r_[0, np.cumsum([row[1] for row in stages])]
    tangent = _slopes(knots, times)
    ends = np.round(times[1:] * hz).astype(int)
    t = np.arange(ends[-1] + 1) / hz
    i = np.minimum(times.searchsorted(t, side="right") - 1, len(stages) - 1)
    h = np.diff(times)[i][:, None]
    u = ((t - times[i]) / h[:, 0])[:, None]
    lip = (
        (1 + 2 * u) * (1 - u) ** 2 * knots[i]
        + u * (1 - u) ** 2 * h * tangent[i]
        + u**2 * (3 - 2 * u) * knots[i + 1]
        + u**2 * (u - 1) * h * tangent[i + 1]
    )
    return lip, dict(zip((row[0] for row in stages), ends.tolist(), strict=True))


def poses(lip, *, offset=(0, 0), yaw=0):
    """Bucket origin and quaternion for each lip pose, turned and shifted on the bed."""
    angle = np.radians(lip[:, 3] + 90) / 2
    turn = np.radians(yaw)
    s, c = np.sin(turn / 2), np.cos(turn / 2)
    a, b = np.sin(angle), np.cos(angle)
    x = lip[:, 0] - BUCKET_LENGTH * np.sin(2 * angle)
    y = lip[:, 1]
    result = np.empty((len(lip), 7))
    result[:, 0] = offset[0] + np.cos(turn) * x - np.sin(turn) * y
    result[:, 1] = offset[1] + np.sin(turn) * x + np.cos(turn) * y
    result[:, 2] = lip[:, 2] - BUCKET_LENGTH * np.cos(2 * angle)
    result[:, 3:] = np.stack([-s * a, c * a, s * b, c * b], axis=1)
    return result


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
    """Level soil and the bucket's own soil kernels, applied in the order of Terrain."""

    def __init__(self, model, dx, hz, *, size=_SIZE, device="cpu", soil=SAND, parts=("steel", "slopes")):
        from hma.world.avalanche import Avalanche
        from hma.world.cutting import Cutting
        from hma.world.payload import Payload
        from hma.world.shell import Shell

        self.dx, self.dt, self.soil, self.parts = dx, 1 / hz, soil, parts
        n = round(size / dx)
        self.height = wp.zeros((1, n, n), dtype=float, device=device)
        self.compaction = wp.zeros_like(self.height)
        self.pose = wp.zeros((1, 2), dtype=wp.transform, device=device)
        self.velocity = wp.zeros((1, 2), dtype=wp.spatial_vector, device=device)
        self.wrench = wp.zeros_like(self.velocity)
        self.tool = Cutting(1, dx, self.dt, device, soil)
        self.shell = Shell(model, 1, dx, self.dt, device, soil)
        self.payload = Payload(1, self.dt, device)
        points = self.shell.points.numpy()
        bounds = points.min(axis=0), points.max(axis=0)
        self.slopes = Avalanche(1, dx, self.dt, device, soil, bounds)

    def step(self, pose, twist):
        """Return the lip and steel reactions without the carried weight."""
        self.pose.assign(np.array([[[0, 0, 9, 0, 0, 0, 1], pose]], dtype=np.float32))
        self.velocity.assign(np.array([[np.zeros(6), twist]], dtype=np.float32))
        self.wrench.zero_()
        args = self.height, self.compaction, self.pose, self.velocity, self.wrench
        self.tool.aim(self.pose, self.velocity)
        self.slopes.tick()
        self.tool.cut(*args)
        lip = self.wrench.numpy()[0, 1].astype(float)
        if "steel" in self.parts:
            self.shell.apply(*args)
        contact = self.wrench.numpy()[0, 1].astype(float)
        inventory = self.tool.inventory
        self.payload.apply(self.pose, self.velocity, inventory, self.wrench, self.tool._flight)
        if "slopes" in self.parts:
            self.slopes.steel(self.height, self.pose, self.shell.points)
            self.slopes.relax(self.height, self.compaction, self.pose)
        return lip, contact - lip

    def material(self):
        """Column mass per area as metres of undisturbed soil."""
        return (self.height.numpy()[0].astype(float) + self.compaction.numpy()[0])


def blocks(field, dx):
    """Average onto 100 mm squares, the coarsest grid, so every grid reports the same areas."""
    k = round(_BLOCK / dx)
    n = len(field) // k
    return field.reshape(n, k, n, k).mean(axis=(1, 3))


def follow(model, path, dx, hz, *, offset=(0, 0), yaw=0, **settings):
    """Measure every stage of one path."""
    lip, ends = sample(path, hz)
    pose = poses(lip, offset=offset, yaw=yaw)
    return measure(Bed(model, dx, hz, **settings), pose, ends, hz)


def measure(bed, pose, ends, hz):
    twist = twists(pose, hz)
    names = {step: name for name, step in ends.items()}
    kg = bed.soil.density * bed.dx**2
    rows, trace = [], []
    lip_work = steel_work = peak = error = 0.0
    for step, (p, v) in enumerate(zip(pose, twist, strict=True)):
        lip, steel = bed.step(p, v)
        inventory = bed.tool.inventory.numpy()[0]
        r = _turned(p[3:], (-0.4, 0, 0.55))
        weight = np.array([0, 0, -9.81 * inventory[1]])
        lip -= np.r_[np.cross(r, weight), weight]
        lip_work -= lip @ v * bed.dt
        steel_work -= steel @ v * bed.dt
        peak = max(peak, np.linalg.norm(lip[3:] + steel[3:]))
        trace.append(inventory.copy())
        if step in names:
            bed.tool.check()
            ground = bed.material()
            air = float(bed.tool.airborne.numpy()[0])
            error = abs(ground.sum() * kg + inventory[1] + air)
            change = blocks(ground, bed.dx)
            rows.append(
                {
                    "stage": names[step],
                    "cell_mm": bed.dx * 1000,
                    "hz": hz,
                    "cut_kg": float(inventory[0]),
                    "held_kg": float(inventory[1]),
                    "spilled_kg": float(inventory[2]),
                    "released_kg": float(inventory[3]),
                    "airborne_kg": air,
                    "raised_kg": float(change.clip(0).sum() * bed.soil.density * _BLOCK**2),
                    "ridge_mm": float(change.max() * 1000),
                    "lip_j": float(lip_work),
                    "steel_j": float(steel_work),
                    "peak_n": float(peak),
                    "mass_error_kg": float(error),
                    "ground": change,
                }
            )
            lip_work = steel_work = peak = 0.0
    return rows, np.array(trace)


def _turned(q, v):
    return np.asarray(v) + 2 * np.cross(q[:3], np.cross(q[:3], v) + q[3] * np.asarray(v))
