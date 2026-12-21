"""Integrate bed pressure on downward projections and drag on leading bucket faces.
Each patch can return at most the elastic work it absorbed during this contact.
"""

import mujoco as mj
import numpy as np
import warp as wp

from hma.machine.kinematics import BUCKET_LENGTH
from hma.world.cutting import _TOOTH
from hma.world.footprint import _DAMPING, _DEPTH, _FRICTION, _STIFFNESS


def _triangles(model):
    parts = ("shell", "runner", "cheek", "rim", "blade", "cutter", "adapter", "tooth")
    prefixes = tuple("bucket_" + part for part in parts)
    for i in np.flatnonzero(model.geom_bodyid == model.body("bucket").id):
        geom = model.geom(i)
        if not geom.name.startswith(prefixes):
            continue
        mesh = geom.dataid[0]
        start = model.mesh_vertadr[mesh]
        vertices = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
        rotation = np.empty(9)
        mj.mju_quat2Mat(rotation, geom.quat)
        points = vertices @ rotation.reshape(3, 3).T + geom.pos
        start = model.mesh_faceadr[mesh]
        yield points[model.mesh_face[start : start + model.mesh_facenum[mesh]]]


def _samples(model, spacing):
    """Lump strip areas onto nodes, integrating linear pressure exactly up to the apex."""
    faces = np.vstack(list(_triangles(model)))
    lengths = np.linalg.norm(np.roll(faces, -1, axis=1) - faces, axis=2)
    order = (lengths.argmin(axis=1)[:, None] + np.arange(3)) % 3
    a, b, c = np.take_along_axis(faces, order[:, :, None], axis=1).transpose(1, 0, 2)
    area = np.cross(b - a, c - a) * 0.5
    divisions = np.maximum(1, np.ceil(lengths / spacing).astype(int))
    u, v = divisions.min(axis=1), divisions.max(axis=1)
    count = (u + 1) * (v + 1)
    face = np.repeat(np.arange(len(count)), count)
    index = np.arange(len(face)) - np.repeat(count.cumsum() - count, count)
    i, j = np.divmod(index, v[face] + 1)
    s, t = i / u[face], j / v[face]
    base = a[face] + s[:, None] * (b - a)[face]
    points = base + t[:, None] * (c[face] - base)
    weight = np.where((s == 0) | (s == 1), 0.5, 1.0) / u[face]
    h = 1.0 / v[face]
    weight *= h * np.where(t == 0, 1 - h / 3, np.where(t == 1, h / 3, 2 * (1 - t)))
    return points, area[face] * weight[:, None]


@wp.kernel
def _contact(
    height: wp.array3d(dtype=float),
    pose: wp.array2d(dtype=wp.transform),
    velocity: wp.array2d(dtype=wp.spatial_vector),
    points: wp.array(dtype=wp.vec3),
    areas: wp.array(dtype=wp.vec3),
    dx: float,
    dt: float,
    stored: wp.array2d(dtype=float),
    partial: wp.array2d(dtype=wp.spatial_vector),
):
    w, lane = wp.tid()
    bucket = pose[w, 1]
    origin = wp.transform_get_translation(bucket)
    mouth = wp.transform_vector(bucket, wp.vec3(1.0, 0.0, 0.0))
    forward = wp.normalize(wp.vec3(mouth[0], mouth[1], 0.0))
    twist = velocity[w, 1]
    n = height.shape[1]
    total = wp.spatial_vector()
    for k in range(lane, points.shape[0], partial.shape[1]):
        energy = stored[w, k]
        stored[w, k] = 0.0
        r = wp.transform_vector(bucket, points[k])
        p = origin + r
        x = p[0] / dx + 0.5 * float(n - 1)
        y = p[1] / dx + 0.5 * float(n - 1)
        if x < -0.5 or x >= float(n) - 0.5 or y < -0.5 or y >= float(n) - 0.5:
            continue
        x = wp.clamp(x, 0.0, float(n - 1))
        y = wp.clamp(y, 0.0, float(n - 1))
        i, j = int(x), int(y)
        ii, jj = wp.min(i + 1, n - 1), wp.min(j + 1, n - 1)
        h00, h10 = height[w, i, j], height[w, ii, j]
        h01, h11 = height[w, i, jj], height[w, ii, jj]
        tooth = points[k][2] >= BUCKET_LENGTH - _TOOTH
        surface = wp.min(wp.min(h00, h10), wp.min(h01, h11))
        if surface <= -_DEPTH:
            surface = height[w, int(x + 0.5), int(y + 0.5)]
            if surface <= -_DEPTH:
                continue
        else:
            a = wp.lerp(h00, h10, x - float(i))
            b = wp.lerp(h01, h11, x - float(i))
            surface = wp.lerp(a, b, y - float(j))
        depth = surface - p[2]
        if depth <= 0.0:
            continue
        speed = wp.spatial_bottom(twist) + wp.cross(wp.spatial_top(twist), r)
        area = wp.transform_vector(bucket, areas[k])
        down = wp.max(0.0, -area[2])
        pressure = _STIFFNESS * depth
        dz = dt * speed[2]
        remaining = wp.max(0.0, depth - dz)
        load = down * wp.max(0.0, _STIFFNESS * remaining - _DAMPING * speed[2])
        if dz > 0.0:
            load = wp.min(load, energy / dz)
        capacity = 0.5 * _STIFFNESS * down * remaining * remaining
        work = wp.min(load, down * _STIFFNESS * remaining) * dz
        stored[w, k] = wp.clamp(energy - work, 0.0, capacity)
        horizontal = wp.vec3(speed[0], speed[1], 0.0)
        shear = (0.5 * _FRICTION * load / wp.max(0.05, wp.length(horizontal))) * horizontal
        if tooth:
            horizontal -= wp.max(0.0, wp.dot(horizontal, forward)) * forward
        direction = horizontal / wp.max(0.01, wp.length(horizontal))
        leading = wp.max(0.0, wp.dot(area, direction))
        drag = wp.min(pressure, _DAMPING * wp.length(horizontal)) * leading
        force = wp.vec3(0.0, 0.0, load) - drag * direction - shear
        total += wp.spatial_vector(wp.cross(r, force), force)
    partial[w, lane] = total


@wp.kernel
def _sum(
    partial: wp.array2d(dtype=wp.spatial_vector),
    wrench: wp.array2d(dtype=wp.spatial_vector),
):
    w = wp.tid()
    total = wp.spatial_vector()
    for lane in range(partial.shape[1]):
        total += partial[w, lane]
    wrench[w, 1] += total


@wp.kernel
def _reset(mask: wp.array(dtype=wp.bool), stored: wp.array2d(dtype=float)):
    w, k = wp.tid()
    if mask[w]:
        stored[w, k] = 0.0


class Shell:
    def __init__(self, model, count, dx, dt, device):
        points, areas = _samples(model, dx * 0.5)
        self.points = wp.array(points, dtype=wp.vec3, device=device)
        self.areas = wp.array(areas, dtype=wp.vec3, device=device)
        self.partial = wp.empty((count, 256), dtype=wp.spatial_vector, device=device)
        self.stored = wp.zeros((count, len(points)), dtype=float, device=device)
        self.dx, self.dt = dx, dt

    def apply(self, height, compaction, pose, velocity, wrench):
        args = [height, pose, velocity, self.points, self.areas, self.dx, self.dt, self.stored]
        wp.launch(_contact, self.partial.shape, [*args, self.partial], device=self.partial.device)
        wp.launch(_sum, self.partial.shape[0], [self.partial, wrench], device=self.partial.device)

    def reset(self, mask=None):
        if mask is None:
            self.stored.zero_()
        else:
            mask = np.asarray(mask)
            if mask.shape != (self.stored.shape[0],) or mask.dtype != np.bool_:
                raise ValueError("Expected one boolean per world")
            device = self.stored.device
            selected = wp.array(mask, dtype=wp.bool, device=device)
            wp.launch(_reset, self.stored.shape, [selected, self.stored], device=device)
