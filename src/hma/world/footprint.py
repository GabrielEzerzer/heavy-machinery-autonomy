"""Dry soil under the two flat shoe runs. Stresses are in Pa, shortening in metres.
The spring, dashpot, plastic hardening and slip regularisation are illustrative.
"""

import math

import warp as wp

from hma.machine.mass import GAUGE, SHOE_WIDTH, TUMBLER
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
):
    w, row = wp.tid()
    centre = wp.transform_get_translation(pose[w, 0])
    q = wp.transform_get_rotation(pose[w, 0])
    normal = wp.quat_rotate(q, wp.vec3(0.0, 0.0, 1.0))
    forward = wp.quat_rotate(q, wp.vec3(1.0, 0.0, 0.0))
    omega = wp.spatial_top(velocity[w, 0])
    linear = wp.spatial_bottom(velocity[w, 0])
    belt = wp.vec2()
    for side in range(2):
        for i in range(ROLLERS):
            belt[side] += v[w, 10 + ROLLERS * side + i] * (RADIUS / float(ROLLERS))

    left = wp.spatial_vector()
    right = wp.spatial_vector()
    n = height.shape[1]
    span = rows.shape[1]
    ix = int(wp.floor(centre[0] / dx + 0.5 * float(n))) - span // 2 + row
    start = int(wp.floor(centre[1] / dx + 0.5 * float(n))) - span // 2
    if ix >= 0 and ix < n and normal[2] > 0.0:
        x = (float(ix) + 0.5 - 0.5 * float(n)) * dx - centre[0]
        for iy in range(wp.max(start, 0), wp.min(start + span, n)):
            y = (float(iy) + 0.5 - 0.5 * float(n)) * dx - centre[1]
            z = -(normal[0] * x + normal[1] * y) / normal[2]
            r = wp.vec3(x, y, z)
            local = wp.quat_rotate_inv(q, r)
            offset = wp.abs(wp.abs(local[1]) - GAUGE * 0.5)
            u = wp.clamp(0.5 + (TUMBLER - wp.abs(local[0])) / dx, 0.0, 1.0)
            t = wp.clamp(0.5 + (SHOE_WIDTH * 0.5 - offset) / dx, 0.0, 1.0)
            cover = u * t
            if cover <= 0.0:
                continue
            h = height[w, ix, iy]
            depth = h - (centre[2] + z)
            if depth <= 0.0:
                continue
            c = compaction[w, ix, iy]
            excess = _STIFFNESS * depth - (_YIELD + _HARDENING * c)
            flow = cover * dt / (0.025 + cover * dt)
            limit = wp.max(0.0, 0.1 * wp.min(_DEPTH, _DEPTH + h + c) - c)
            sink = wp.clamp(flow * excess / (_STIFFNESS + _HARDENING), 0.0, limit)
            surface = h - sink
            height[w, ix, iy] = surface
            compaction[w, ix, iy] = c + (h - surface)

            speed = linear + wp.cross(omega, r)
            pressure = wp.max(0.0, _STIFFNESS * (depth - sink) - _DAMPING * speed[2])
            index = wp.where(local[1] > 0.0, 0, 1)
            relative = speed - belt[index] * forward
            slip = wp.vec2(relative[0], relative[1])
            shear = -wp.min(_SHEAR, _FRICTION * pressure / wp.max(1.0e-8, wp.length(slip)))
            force = cover * dx * dx * wp.vec3(shear * slip[0], shear * slip[1], pressure)
            wrench = wp.spatial_vector(wp.cross(r, force), force)
            if index == 0:
                left += wrench
            else:
                right += wrench
    rows[w, row, 0] = left
    rows[w, row, 1] = right


@wp.kernel
def _reduce(
    pose: wp.array2d(dtype=wp.transform),
    rows: wp.array3d(dtype=wp.spatial_vector),
    loads: wp.array2d(dtype=float),
    forces: wp.array2d(dtype=float),
):
    w = wp.tid()
    q = wp.transform_get_rotation(pose[w, 0])
    forward = wp.quat_rotate(q, wp.vec3(1.0, 0.0, 0.0))
    for side in range(2):
        wrench = wp.spatial_vector()
        for row in range(rows.shape[1]):
            wrench += rows[w, row, side]
        force = wp.spatial_bottom(wrench)
        moment = wp.quat_rotate_inv(q, wp.spatial_top(wrench))
        traction = forward[0] * force[0] + forward[1] * force[1]
        loads[w, side] = force[2]
        for j in range(3):
            forces[w, j] += force[j]
            forces[w, j + 3] += moment[j]
        for i in range(ROLLERS):
            forces[w, 10 + ROLLERS * side + i] -= RADIUS * traction / float(ROLLERS)


class Footprint:
    def __init__(self, count, dx, dt, device):
        radius = math.hypot(TUMBLER, (GAUGE + SHOE_WIDTH) / 2)
        span = 2 * math.ceil(radius / dx + 1) + 1
        self.dx, self.dt = dx, dt
        self.rows = wp.empty((count, span, 2), dtype=wp.spatial_vector, device=device)
        self.loads = wp.empty((count, 2), dtype=float, device=device)

    def apply(self, height, compaction, pose, velocity, v, forces):
        wp.launch(
            _patch,
            dim=self.rows.shape[:2],
            inputs=[height, compaction, pose, velocity, v, self.dx, self.dt, self.rows],
            device=self.rows.device,
        )
        wp.launch(
            _reduce,
            dim=self.loads.shape[0],
            inputs=[pose, self.rows, self.loads, forces],
            device=self.rows.device,
        )
