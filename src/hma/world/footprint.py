"""Columns store normal compression and bounded tangential stretch under the tracks.
Weight stretch by the square root of coverage so a growing patch cannot create spring energy.
"""

import math

import numpy as np
import warp as wp

from hma.machine.mass import GAUGE, SHOE_WIDTH, TRACK_HEIGHT, TUMBLER
from hma.world.drive import RADIUS, ROLLERS
from hma.world.material import SAND

_DEPTH = 2.0
_DAMPING = 1.8e5
_SHEAR_DAMPING = 7.0e4
_WIDTH = 8


@wp.func
def _bounded(value: wp.vec3, limit: float):
    return value * wp.min(1.0, limit / wp.max(1.0e-12, wp.length(value)))


@wp.struct
class _Cell:
    wrench: wp.spatial_vector
    area: float
    pull: float


@wp.kernel
def _patch(
    height: wp.array3d(dtype=float),
    compaction: wp.array3d(dtype=float),
    pose: wp.array2d(dtype=wp.transform),
    velocity: wp.array2d(dtype=wp.spatial_vector),
    v: wp.array2d(dtype=float),
    dx: float,
    dt: float,
    modulus: float,
    hardening: float,
    yield_pressure: float,
    friction: float,
    cohesion: float,
    history: wp.array3d(dtype=wp.vec4),
    width: int,
    sides: wp.array3d(dtype=wp.int8),
    cells: wp.array3d(dtype=_Cell),
    bed_change: wp.array(dtype=wp.float64),
):
    w, row, lane = wp.tid()
    settled = wp.float64(0.0)
    centre = wp.transform_get_translation(pose[w, 0])
    q = wp.transform_get_rotation(pose[w, 0])
    normal = wp.quat_rotate(q, wp.vec3(0.0, 0.0, 1.0))
    forward = wp.quat_rotate(q, wp.vec3(1.0, 0.0, 0.0))
    lateral = wp.quat_rotate(q, wp.vec3(0.0, 1.0, 0.0))
    mid = 0.5 * TRACK_HEIGHT
    flip = wp.where(normal[2] >= 0.0, 1.0, -1.0)
    up = flip * normal
    vertical = forward[2] * forward + up[2] * up
    horizontal = wp.normalize(up[2] * forward - forward[2] * up)
    omega = wp.spatial_top(velocity[w, 0])
    linear = wp.spatial_bottom(velocity[w, 0])
    belt = wp.vec2()
    for side in range(2):
        for i in range(ROLLERS):
            belt[side] += v[w, 10 + ROLLERS * side + i] * (RADIUS / float(ROLLERS))

    n = height.shape[1]
    span = cells.shape[1]
    ix = int(wp.floor(centre[0] / dx + 0.5 * float(n))) - span // 2 + row
    start = int(wp.floor(centre[1] / dx + 0.5 * float(n))) - span // 2
    a = (ix % span + span) % span
    x = (float(ix) + 0.5 - 0.5 * float(n)) * dx - centre[0]
    for iy in range(start + lane * width, start + wp.min(span, (lane + 1) * width)):
        b = (iy % span + span) % span
        sides[w, row, iy - start] = wp.int8(-1)
        previous = history[w, a, b]
        history[w, a, b] = wp.vec4()
        if ix >= 0 and ix < n and iy >= 0 and iy < n and vertical[2] > 1.0e-8:
            y = (float(iy) + 0.5 - 0.5 * float(n)) * dx - centre[1]
            h = height[w, ix, iy]
            if h <= -_DEPTH:
                continue
            r = wp.vec3(x, y, h - centre[2])
            local = wp.quat_rotate_inv(q, r)
            offset = local[1] - wp.sign(local[1]) * (0.5 * GAUGE)
            t = wp.clamp(0.5 + (0.5 * SHOE_WIDTH - wp.abs(offset)) / dx, 0.0, 1.0)
            if t <= 0.0:
                continue
            cover = t * t * (3.0 - 2.0 * t)
            gradient = -wp.sign(offset) * 6.0 * t * (1.0 - t) / dx
            below = (mid - local[2]) * flip
            depth = mid - below
            if depth <= 0.0:
                continue
            axis = up
            drop = 0.0
            along = local[0] - wp.clamp(local[0], -TUMBLER, TUMBLER)
            radial = along * forward - below * up
            if along != 0.0 and radial[2] <= 0.0:
                depth = mid - wp.length(radial)
                axis = -wp.normalize(radial)
            else:
                projection = wp.dot(r - mid * normal, horizontal)
                end = mid + TUMBLER * wp.dot(forward, horizontal) - wp.abs(projection)
                if end < depth:
                    depth = end
                    axis = -wp.sign(projection) * horizontal
                    end_centre = mid * normal + wp.sign(projection) * TUMBLER * forward
                    drop = wp.dot(r - end_centre, vertical) / vertical[2]
            if depth <= 0.0:
                continue
            c = compaction[w, ix, iy]
            excess = modulus * depth * axis[2] - (yield_pressure + hardening * c)
            flow = cover * dt / (0.025 + cover * dt)
            limit = wp.max(0.0, 0.1 * wp.min(_DEPTH, _DEPTH + h + c) - c)
            stiffness = modulus * axis[2] * axis[2] + hardening
            sink = wp.clamp(flow * excess / stiffness, 0.0, limit)
            surface = h - sink
            height[w, ix, iy] = surface
            compaction[w, ix, iy] = c + (h - surface)
            settled += wp.float64(surface) - wp.float64(h)
            settled += wp.float64(compaction[w, ix, iy]) - wp.float64(c)

            depth -= sink * axis[2]
            tangent = wp.cross(lateral, axis)
            edge = 0.5 * modulus * depth * depth * dx * dx * gradient * lateral
            moment = wp.cross(r, edge)
            r[2] -= drop + sink
            r -= depth * axis
            speed = linear + wp.cross(omega, r)
            pressure = wp.max(0.0, modulus * depth - _DAMPING * wp.dot(speed, axis))
            index = wp.where(local[1] > 0.0, 0, 1)
            slip = speed - wp.dot(speed, axis) * axis - belt[index] * tangent
            key = wp.sign(local[1]) * float(ix * n + iy + 1)
            stretch = wp.vec3()
            if previous[3] == key:
                stretch = wp.vec3(previous[0], previous[1], previous[2])
                stretch -= wp.dot(stretch, axis) * axis
            weight = wp.sqrt(cover)
            k = 0.5 * modulus
            limit = wp.where(pressure > 0.0, friction * pressure + cohesion, 0.0)
            stretch = _bounded(stretch + dt * weight * slip, weight * limit / k)
            history[w, a, b] = wp.vec4(stretch[0], stretch[1], stretch[2], key)
            shear = -_bounded(k / weight * stretch + _SHEAR_DAMPING * slip, limit)
            area = cover * dx * dx
            force = area * (shear + pressure * axis)
            cell = _Cell()
            cell.wrench = wp.spatial_vector(moment + wp.cross(r, force), edge + force)
            cell.area = area
            cell.pull = wp.dot(shear, tangent)
            cells[w, row, iy - start] = cell
            sides[w, row, iy - start] = wp.int8(index)
    if bed_change and settled != wp.float64(0.0):
        wp.atomic_add(bed_change, w, settled)


@wp.kernel
def _sum(
    sides: wp.array3d(dtype=wp.int8),
    cells: wp.array3d(dtype=_Cell),
    rows: wp.array3d(dtype=wp.spatial_vector),
    drive: wp.array2d(dtype=wp.vec2),
):
    w, row = wp.tid()
    left = wp.spatial_vector()
    right = wp.spatial_vector()
    traction = wp.vec2()
    for col in range(sides.shape[2]):
        index = int(sides[w, row, col])
        if index < 0:
            continue
        cell = cells[w, row, col]
        traction[index] += cell.area * cell.pull
        if index == 0:
            left += cell.wrench
        else:
            right += cell.wrench
    drive[w, row] = traction
    rows[w, row, 0] = left
    rows[w, row, 1] = right


@wp.kernel
def _reduce(
    pose: wp.array2d(dtype=wp.transform),
    rows: wp.array3d(dtype=wp.spatial_vector),
    drive: wp.array2d(dtype=wp.vec2),
    loads: wp.array2d(dtype=float),
    forces: wp.array2d(dtype=float),
):
    w = wp.tid()
    q = wp.transform_get_rotation(pose[w, 0])
    for side in range(2):
        wrench = wp.spatial_vector()
        traction = wp.float32(0.0)
        for row in range(rows.shape[1]):
            wrench += rows[w, row, side]
            traction += drive[w, row][side]
        force = wp.spatial_bottom(wrench)
        moment = wp.quat_rotate_inv(q, wp.spatial_top(wrench))
        loads[w, side] = force[2]
        for j in range(3):
            forces[w, j] += force[j]
            forces[w, j + 3] += moment[j]
        for i in range(ROLLERS):
            forces[w, 10 + ROLLERS * side + i] -= RADIUS * traction / float(ROLLERS)


@wp.kernel
def _reset(mask: wp.array(dtype=wp.bool), history: wp.array3d(dtype=wp.vec4)):
    w, i, j = wp.tid()
    if mask[w]:
        history[w, i, j] = wp.vec4()


class Footprint:
    def __init__(self, count, dx, dt, device, soil=SAND):
        radius = math.hypot(TUMBLER + TRACK_HEIGHT / 2, (GAUGE + SHOE_WIDTH) / 2, TRACK_HEIGHT)
        span = 2 * math.ceil(radius / dx + 1) + 1
        self.dx, self.dt = dx, dt
        self.soil = soil
        self.history = wp.zeros((count, span, span), dtype=wp.vec4, device=device)
        self.width = _WIDTH if wp.get_device(device).is_cuda else span
        self.sides = wp.empty((count, span, span), dtype=wp.int8, device=device)
        self.cells = wp.empty((count, span, span), dtype=_Cell, device=device)
        self.rows = wp.empty((count, span, 2), dtype=wp.spatial_vector, device=device)
        self.drive = wp.empty((count, span), dtype=wp.vec2, device=device)
        self.loads = wp.empty((count, 2), dtype=float, device=device)
        self.change = None

    def reset(self, mask=None):
        if mask is None:
            self.history.zero_()
        else:
            mask = np.asarray(mask)
            if mask.shape != (self.history.shape[0],) or mask.dtype != np.bool_:
                raise ValueError("Expected one boolean per world")
            device = self.history.device
            selected = wp.array(mask, dtype=wp.bool, device=device)
            wp.launch(_reset, self.history.shape, [selected, self.history], device=device)

    def apply(self, height, compaction, pose, velocity, v, forces):
        soil = self.soil
        wp.launch(
            _patch,
            dim=(*self.drive.shape, math.ceil(self.drive.shape[1] / self.width)),
            inputs=[
                height,
                compaction,
                pose,
                velocity,
                v,
                self.dx,
                self.dt,
                soil.stiffness,
                soil.hardening,
                soil.yield_pressure,
                soil.friction,
                soil.cohesion,
                self.history,
                self.width,
                self.sides,
                self.cells,
                self.change,
            ],
            device=self.rows.device,
        )
        wp.launch(
            _sum,
            dim=self.drive.shape,
            inputs=[self.sides, self.cells, self.rows, self.drive],
            device=self.rows.device,
        )
        wp.launch(
            _reduce,
            dim=self.loads.shape[0],
            inputs=[pose, self.rows, self.drive, self.loads, forces],
            device=self.rows.device,
        )
