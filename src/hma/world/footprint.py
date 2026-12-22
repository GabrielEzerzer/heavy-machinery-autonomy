"""Columns store normal compression and bounded tangential stretch under the tracks.
Weight stretch by the square root of coverage so a growing patch cannot create spring energy.
"""

import math

import numpy as np
import warp as wp

from hma.machine.mass import GAUGE, SHOE_WIDTH, TRACK_HEIGHT, TUMBLER
from hma.world.drive import RADIUS, ROLLERS
from hma.world.material import SAND

wp.set_module_options({"enable_backward": False})

_DEPTH = 2.0
_DAMPING = 1.8e5
_SHEAR_DAMPING = 7.0e4


@wp.func
def _bounded(value: wp.vec3, limit: float):
    return value * wp.min(1.0, limit / wp.max(1.0e-12, wp.length(value)))


@wp.func
def _accumulate_cell(
    height: wp.array3d(dtype=float),
    compaction: wp.array3d(dtype=float),
    history: wp.array3d(dtype=wp.vec4),
    w: int,
    ix: int,
    iy: int,
    a: int,
    b: int,
    n: int,
    x: float,
    y: float,
    centre: wp.vec3,
    q: wp.quat,
    normal: wp.vec3,
    forward: wp.vec3,
    lateral: wp.vec3,
    mid: float,
    flip: float,
    up: wp.vec3,
    vertical: wp.vec3,
    horizontal: wp.vec3,
    omega: wp.vec3,
    linear: wp.vec3,
    belt: wp.vec2,
    dx: float,
    dt: float,
    modulus: float,
    hardening: float,
    yield_pressure: float,
    friction: float,
    cohesion: float,
):
    previous = history[w, a, b]
    if previous[3] != 0.0:
        history[w, a, b] = wp.vec4()
    if ix < 0 or ix >= n or iy < 0 or iy >= n or vertical[2] <= 1.0e-8:
        return -1, wp.spatial_vector(), wp.float32(0.0)
    h = height[w, ix, iy]
    if h <= -_DEPTH:
        return -1, wp.spatial_vector(), wp.float32(0.0)
    r = wp.vec3(x, y, h - centre[2])
    local = wp.quat_rotate_inv(q, r)
    offset = local[1] - wp.sign(local[1]) * (0.5 * GAUGE)
    t = wp.clamp(0.5 + (0.5 * SHOE_WIDTH - wp.abs(offset)) / dx, 0.0, 1.0)
    if t <= 0.0:
        return -1, wp.spatial_vector(), wp.float32(0.0)
    cover = t * t * (3.0 - 2.0 * t)
    gradient = -wp.sign(offset) * 6.0 * t * (1.0 - t) / dx
    below = (mid - local[2]) * flip
    depth = mid - below
    if depth <= 0.0:
        return -1, wp.spatial_vector(), wp.float32(0.0)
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
        return -1, wp.spatial_vector(), wp.float32(0.0)
    c = compaction[w, ix, iy]
    excess = modulus * depth * axis[2] - (yield_pressure + hardening * c)
    flow = cover * dt / (0.025 + cover * dt)
    limit = wp.max(0.0, 0.1 * wp.min(_DEPTH, _DEPTH + h + c) - c)
    stiffness = modulus * axis[2] * axis[2] + hardening
    sink = wp.clamp(flow * excess / stiffness, 0.0, limit)
    surface = h - sink
    height[w, ix, iy] = surface
    compaction[w, ix, iy] = c + (h - surface)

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
    trac = area * wp.dot(shear, tangent)
    wrench = wp.spatial_vector(moment + wp.cross(r, force), edge + force)
    return index, wrench, trac


@wp.kernel
def _patch_row(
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
    rows: wp.array4d(dtype=wp.spatial_vector),
    drive: wp.array3d(dtype=wp.vec2),
    span: int,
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
    ix = int(wp.floor(centre[0] / dx + 0.5 * float(n))) - span // 2 + row
    start = int(wp.floor(centre[1] / dx + 0.5 * float(n))) - span // 2
    a = (ix % span + span) % span
    x = (float(ix) + 0.5 - 0.5 * float(n)) * dx - centre[0]
    for iy in range(start, start + span):
        b = (iy % span + span) % span
        y = (float(iy) + 0.5 - 0.5 * float(n)) * dx - centre[1]
        index, wrench, trac = _accumulate_cell(
            height,
            compaction,
            history,
            w,
            ix,
            iy,
            a,
            b,
            n,
            x,
            y,
            centre,
            q,
            normal,
            forward,
            lateral,
            mid,
            flip,
            up,
            vertical,
            horizontal,
            omega,
            linear,
            belt,
            dx,
            dt,
            modulus,
            hardening,
            yield_pressure,
            friction,
            cohesion,
        )
        if index == 0:
            left += wrench
            traction[0] += trac
        elif index == 1:
            right += wrench
            traction[1] += trac
    drive[w, 0, row] = traction
    rows[w, 0, row, 0] = left
    rows[w, 0, row, 1] = right


@wp.kernel
def _patch_col(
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
    rows: wp.array4d(dtype=wp.spatial_vectord),
    drive: wp.array3d(dtype=wp.vec2d),
    span: int,
    tiles: int,
):
    w, tile, col = wp.tid()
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

    left = wp.spatial_vectord()
    right = wp.spatial_vectord()
    traction = wp.vec2d()
    n = height.shape[1]
    start_x = int(wp.floor(centre[0] / dx + 0.5 * float(n))) - span // 2
    iy = int(wp.floor(centre[1] / dx + 0.5 * float(n))) - span // 2 + col
    b = (iy % span + span) % span
    y = (float(iy) + 0.5 - 0.5 * float(n)) * dx - centre[1]
    chunk = (span + tiles - 1) // tiles
    r0 = tile * chunk
    r1 = wp.min(r0 + chunk, span)
    for row in range(r0, r1):
        ix = start_x + row
        a = (ix % span + span) % span
        x = (float(ix) + 0.5 - 0.5 * float(n)) * dx - centre[0]
        index, wrench, trac = _accumulate_cell(
            height,
            compaction,
            history,
            w,
            ix,
            iy,
            a,
            b,
            n,
            x,
            y,
            centre,
            q,
            normal,
            forward,
            lateral,
            mid,
            flip,
            up,
            vertical,
            horizontal,
            omega,
            linear,
            belt,
            dx,
            dt,
            modulus,
            hardening,
            yield_pressure,
            friction,
            cohesion,
        )
        if index == 0:
            left += wp.spatial_vectord(
                wp.float64(wrench[0]),
                wp.float64(wrench[1]),
                wp.float64(wrench[2]),
                wp.float64(wrench[3]),
                wp.float64(wrench[4]),
                wp.float64(wrench[5]),
            )
            traction[0] += wp.float64(trac)
        elif index == 1:
            right += wp.spatial_vectord(
                wp.float64(wrench[0]),
                wp.float64(wrench[1]),
                wp.float64(wrench[2]),
                wp.float64(wrench[3]),
                wp.float64(wrench[4]),
                wp.float64(wrench[5]),
            )
            traction[1] += wp.float64(trac)
    drive[w, tile, col] = traction
    rows[w, tile, col, 0] = left
    rows[w, tile, col, 1] = right


@wp.kernel
def _reduce_lanes(
    rows: wp.array4d(dtype=wp.spatial_vectord),
    drive: wp.array3d(dtype=wp.vec2d),
    partial_rows: wp.array3d(dtype=wp.spatial_vectord),
    partial_drive: wp.array2d(dtype=wp.vec2d),
):
    w, lane = wp.tid()
    ntiles = rows.shape[1]
    span = rows.shape[2]
    total = ntiles * span
    lanes = partial_drive.shape[1]
    left_w = wp.spatial_vectord()
    right_w = wp.spatial_vectord()
    tr = wp.vec2d()
    for idx in range(lane, total, lanes):
        tile = idx // span
        col = idx - tile * span
        left_w += rows[w, tile, col, 0]
        right_w += rows[w, tile, col, 1]
        tr += drive[w, tile, col]
    partial_rows[w, lane, 0] = left_w
    partial_rows[w, lane, 1] = right_w
    partial_drive[w, lane] = tr


@wp.kernel
def _reduce_cpu(
    pose: wp.array2d(dtype=wp.transform),
    rows: wp.array4d(dtype=wp.spatial_vector),
    drive: wp.array3d(dtype=wp.vec2),
    loads: wp.array2d(dtype=float),
    forces: wp.array2d(dtype=float),
):
    w = wp.tid()
    q = wp.transform_get_rotation(pose[w, 0])
    span = rows.shape[2]
    left_w = wp.spatial_vector()
    right_w = wp.spatial_vector()
    left_t = wp.float32(0.0)
    right_t = wp.float32(0.0)
    for row in range(span):
        left_w += rows[w, 0, row, 0]
        right_w += rows[w, 0, row, 1]
        tr = drive[w, 0, row]
        left_t += tr[0]
        right_t += tr[1]
    for side in range(2):
        wrench = left_w if side == 0 else right_w
        traction = left_t if side == 0 else right_t
        force = wp.spatial_bottom(wrench)
        moment = wp.quat_rotate_inv(q, wp.spatial_top(wrench))
        loads[w, side] = force[2]
        for j in range(3):
            forces[w, j] += force[j]
            forces[w, j + 3] += moment[j]
        for i in range(ROLLERS):
            forces[w, 10 + ROLLERS * side + i] -= RADIUS * traction / float(ROLLERS)


@wp.kernel
def _reduce_cuda(
    pose: wp.array2d(dtype=wp.transform),
    partial_rows: wp.array3d(dtype=wp.spatial_vectord),
    partial_drive: wp.array2d(dtype=wp.vec2d),
    loads: wp.array2d(dtype=float),
    forces: wp.array2d(dtype=float),
):
    w = wp.tid()
    q = wp.transform_get_rotation(pose[w, 0])
    count = partial_drive.shape[1]
    left_w = wp.spatial_vectord()
    right_w = wp.spatial_vectord()
    left_t = wp.float64(0.0)
    right_t = wp.float64(0.0)
    for i in range(count):
        left_w += partial_rows[w, i, 0]
        right_w += partial_rows[w, i, 1]
        tr = partial_drive[w, i]
        left_t += tr[0]
        right_t += tr[1]
    for side in range(2):
        wrench = left_w if side == 0 else right_w
        traction = wp.float32(left_t) if side == 0 else wp.float32(right_t)
        top = wp.vec3(wp.float32(wrench[0]), wp.float32(wrench[1]), wp.float32(wrench[2]))
        force = wp.vec3(wp.float32(wrench[3]), wp.float32(wrench[4]), wp.float32(wrench[5]))
        moment = wp.quat_rotate_inv(q, top)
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
        dev = wp.get_device(device)
        self._is_cuda = dev.is_cuda
        self._span = span
        if dev.is_cuda:
            self._tiles = 8 if count == 1 else (4 if count <= 8 else (2 if count <= 16 else 1))
        else:
            self._tiles = 1
        self.history = wp.zeros((count, span, span), dtype=wp.vec4, device=device)
        if dev.is_cuda:
            self.rows = wp.empty(
                (count, self._tiles, span, 2), dtype=wp.spatial_vectord, device=device
            )
            self.drive = wp.empty((count, self._tiles, span), dtype=wp.vec2d, device=device)
            self._reduce_lanes = 32
            self._partial_rows = wp.empty(
                (count, self._reduce_lanes, 2), dtype=wp.spatial_vectord, device=device
            )
            self._partial_drive = wp.empty(
                (count, self._reduce_lanes), dtype=wp.vec2d, device=device
            )
        else:
            self.rows = wp.empty((count, 1, span, 2), dtype=wp.spatial_vector, device=device)
            self.drive = wp.empty((count, 1, span), dtype=wp.vec2, device=device)
        self.loads = wp.empty((count, 2), dtype=float, device=device)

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
        common = [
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
            self.rows,
            self.drive,
            self._span,
        ]
        if self._is_cuda:
            wp.launch(
                _patch_col,
                dim=self.rows.shape[:3],
                inputs=[*common, self._tiles],
                device=self.rows.device,
            )
            wp.launch(
                _reduce_lanes,
                dim=(self.loads.shape[0], self._reduce_lanes),
                inputs=[self.rows, self.drive, self._partial_rows, self._partial_drive],
                device=self.rows.device,
            )
            wp.launch(
                _reduce_cuda,
                dim=self.loads.shape[0],
                inputs=[pose, self._partial_rows, self._partial_drive, self.loads, forces],
                device=self.rows.device,
            )
        else:
            wp.launch(
                _patch_row,
                dim=(self.rows.shape[0], self._span),
                inputs=common,
                device=self.rows.device,
            )
            wp.launch(
                _reduce_cpu,
                dim=self.loads.shape[0],
                inputs=[pose, self.rows, self.drive, self.loads, forces],
                device=self.rows.device,
            )
