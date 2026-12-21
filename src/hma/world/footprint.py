"""Each soil column stores half the spring stiffness times covered area times penetration squared.
Both the capsule normal and the lateral coverage gradient contribute to the reaction.
"""

import math

import warp as wp

from hma.machine.mass import GAUGE, SHOE_WIDTH, TRACK_HEIGHT, TUMBLER
from hma.world.drive import RADIUS, ROLLERS

_DEPTH = 2.0
_YIELD = 1600.0 * 9.81 * _DEPTH / 2.0
_STIFFNESS = 4.0e6
_HARDENING = 1.5e6
_DAMPING = 1.8e5
_SHEAR = 7.0e4
_FRICTION = math.tan(math.radians(30))


@wp.kernel
def _patch(
    height: wp.array3d(dtype=float),
    compaction: wp.array3d(dtype=float),
    pose: wp.array2d(dtype=wp.transform),
    velocity: wp.array2d(dtype=wp.spatial_vector),
    v: wp.array2d(dtype=float),
    dx: float,
    dt: float,
    rows: wp.array3d(dtype=wp.spatial_vector),
    drive: wp.array2d(dtype=wp.vec2),
):
    w, row = wp.tid()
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

    left = wp.spatial_vector()
    right = wp.spatial_vector()
    traction = wp.vec2()
    n = height.shape[1]
    span = rows.shape[1]
    ix = int(wp.floor(centre[0] / dx + 0.5 * float(n))) - span // 2 + row
    start = int(wp.floor(centre[1] / dx + 0.5 * float(n))) - span // 2
    if ix >= 0 and ix < n and vertical[2] > 1.0e-8:
        x = (float(ix) + 0.5 - 0.5 * float(n)) * dx - centre[0]
        for iy in range(wp.max(start, 0), wp.min(start + span, n)):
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
            excess = _STIFFNESS * depth * axis[2] - (_YIELD + _HARDENING * c)
            flow = cover * dt / (0.025 + cover * dt)
            limit = wp.max(0.0, 0.1 * wp.min(_DEPTH, _DEPTH + h + c) - c)
            stiffness = _STIFFNESS * axis[2] * axis[2] + _HARDENING
            sink = wp.clamp(flow * excess / stiffness, 0.0, limit)
            surface = h - sink
            height[w, ix, iy] = surface
            compaction[w, ix, iy] = c + (h - surface)

            depth -= sink * axis[2]
            tangent = wp.cross(lateral, axis)
            edge = 0.5 * _STIFFNESS * depth * depth * dx * dx * gradient * lateral
            moment = wp.cross(r, edge)
            r[2] -= drop + sink
            r -= depth * axis
            speed = linear + wp.cross(omega, r)
            pressure = wp.max(0.0, _STIFFNESS * depth - _DAMPING * wp.dot(speed, axis))
            index = wp.where(local[1] > 0.0, 0, 1)
            slip = speed - wp.dot(speed, axis) * axis - belt[index] * tangent
            shear = -wp.min(_SHEAR, _FRICTION * pressure / wp.max(1.0e-8, wp.length(slip)))
            area = cover * dx * dx
            force = area * (shear * slip + pressure * axis)
            traction[index] += area * shear * wp.dot(slip, tangent)
            wrench = wp.spatial_vector(moment + wp.cross(r, force), edge + force)
            if index == 0:
                left += wrench
            else:
                right += wrench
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


class Footprint:
    def __init__(self, count, dx, dt, device):
        radius = math.hypot(TUMBLER + TRACK_HEIGHT / 2, (GAUGE + SHOE_WIDTH) / 2, TRACK_HEIGHT)
        span = 2 * math.ceil(radius / dx + 1) + 1
        self.dx, self.dt = dx, dt
        self.rows = wp.empty((count, span, 2), dtype=wp.spatial_vector, device=device)
        self.drive = wp.empty((count, span), dtype=wp.vec2, device=device)
        self.loads = wp.empty((count, 2), dtype=float, device=device)

    def apply(self, height, compaction, pose, velocity, v, forces):
        wp.launch(
            _patch,
            dim=self.rows.shape[:2],
            inputs=[height, compaction, pose, velocity, v, self.dx, self.dt, self.rows, self.drive],
            device=self.rows.device,
        )
        wp.launch(
            _reduce,
            dim=self.loads.shape[0],
            inputs=[pose, self.rows, self.drive, self.loads, forces],
            device=self.rows.device,
        )
