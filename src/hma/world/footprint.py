"""Columns store normal compression and bounded tangential stretch under the tracks.
Weight stretch by the square root of coverage so a growing patch cannot create spring energy.
"""

import math
from typing import Any

import numpy as np
import warp as wp

from hma.machine.mass import GAUGE, SHOE_WIDTH, TRACK_HEIGHT, TUMBLER
from hma.world.drive import RADIUS, ROLLERS
from hma.world.lanes import dot, fused, keep_float, kept_float, product, wait_block
from hma.world.material import SAND

wp.set_module_options({"enable_backward": False})

_DEPTH = 2.0
_DAMPING = 1.8e5
_SHEAR_DAMPING = 7.0e4
_WIDTH = 8
_LANES = 256
_HELD = 512
_HELD_COUNT = 8 * _HELD
_BITS = 1 << _WIDTH
_MARGIN = 1.0e-3
_Strip = wp.types.vector(length=_WIDTH, dtype=float)
_Cell = wp.types.vector(length=8, dtype=float)
_Flags = wp.types.vector(length=_WIDTH, dtype=wp.int8)
_Words = wp.types.vector(length=8, dtype=int)
_Side = wp.types.vector(length=7, dtype=float)


@wp.func_native("tile.data(i) = value;")
def _put(tile: Any, i: int, value: Any):
    """Write to block memory without the barrier that comes with an assignment in Warp."""


@wp.func
def _bounded(value: wp.vec3, limit: float):
    return value * wp.min(1.0, limit / wp.max(1.0e-12, wp.length(value)))


@wp.func
def _unrotate(q: wp.quat, r: wp.vec3, swap: wp.bool):
    """Rotate into the body with a fixed rounding. The columns and their sum each keep their own."""
    axis = wp.vec3(q[0], q[1], q[2])
    c = 2.0 * q[3] * q[3] - 1.0
    d = 2.0 * dot(axis, r)
    side = q[3] * wp.cross(axis, r) * 2.0
    x = fused(c, r[0], product(axis[0], d))
    if swap:
        x = fused(axis[0], d, product(c, r[0]))
    y = fused(c, r[1], product(axis[1], d))
    z = fused(c, r[2], product(axis[2], d))
    return wp.vec3(x, y, z) - side


@wp.struct
class _Bed:
    height: wp.array3d(dtype=float)
    compaction: wp.array3d(dtype=float)
    dx: float
    dt: float
    modulus: float
    hardening: float
    yield_pressure: float
    friction: float
    cohesion: float


@wp.struct
class _Frame:
    corner: wp.vec2i
    centre: wp.vec3
    q: wp.quat
    normal: wp.vec3
    forward: wp.vec3
    lateral: wp.vec3
    flip: float
    vertical: wp.vec3
    horizontal: wp.vec3
    omega: wp.vec3
    linear: wp.vec3
    belt: wp.vec2
    by_x: wp.vec4
    by_y: wp.vec4
    by_z: wp.vec4
    rest: wp.vec4


@wp.func
def _locate(pose: wp.transform, velocity: wp.spatial_vector, dx: float, n: int, span: int):
    q = wp.transform_get_rotation(pose)
    f = _Frame()
    f.centre = wp.transform_get_translation(pose)
    f.q = q
    f.normal = wp.quat_rotate(q, wp.vec3(0.0, 0.0, 1.0))
    f.forward = wp.quat_rotate(q, wp.vec3(1.0, 0.0, 0.0))
    f.lateral = wp.quat_rotate(q, wp.vec3(0.0, 1.0, 0.0))
    f.flip = wp.where(f.normal[2] >= 0.0, 1.0, -1.0)
    up = f.flip * f.normal
    f.vertical = f.forward[2] * f.forward + up[2] * up
    f.horizontal = wp.normalize(up[2] * f.forward - f.forward[2] * up)
    f.omega = wp.spatial_top(velocity)
    f.linear = wp.spatial_bottom(velocity)
    n0, f0, l0, h0 = f.normal, f.forward, f.lateral, f.horizontal
    f.by_x = wp.vec4(n0[0], f0[0], l0[0], h0[0])
    f.by_y = wp.vec4(n0[1], f0[1], l0[1], h0[1])
    f.by_z = wp.vec4(n0[2], f0[2], l0[2], h0[2])
    f.rest = wp.vec4(0.0, 0.0, 0.0, -0.5 * TRACK_HEIGHT * wp.dot(h0, n0))
    for axis in range(2):
        f.corner[axis] = int(wp.floor(f.centre[axis] / dx + 0.5 * float(n))) - span // 2
    return f


@wp.func
def _near(flip: float, r: wp.vec4, dx: float):
    """Whether a track may press on a column, with a margin for rounding.

    The column is measured along the normal, forward, lateral and level axes of the tracks.
    """
    mid = 0.5 * TRACK_HEIGHT
    reach = TUMBLER + mid + _MARGIN
    off = wp.abs(wp.abs(r[2]) - 0.5 * GAUGE)
    deep = mid - (mid - r[0]) * flip
    far = wp.abs(r[1]) >= reach and wp.abs(r[3]) >= reach
    return not (far or off >= 0.5 * (SHOE_WIDTH + dx) + _MARGIN or deep <= -_MARGIN)


@wp.func
def _hold(held: Any, cells: wp.array2d(dtype=_Cell), w: int, item: int, cell: _Cell):
    """Leave what a column bears where the block can read it. The first ones stay on the chip."""
    if item >= _HELD:
        cells[w, item] = cell
        return
    for i in range(8):
        _put(held, 8 * item + i, cell[i])


@wp.func
def _held(held: Any, cells: wp.array2d(dtype=_Cell), w: int, item: int):
    if item >= _HELD:
        return cells[w, item]
    cell = _Cell()
    for i in range(8):
        cell[i] = held[8 * item + i]
    return cell


@wp.func
def _press(
    bed: _Bed,
    f: _Frame,
    w: int,
    ix: int,
    iy: int,
    at: wp.vec2i,
    history: wp.array3d(dtype=wp.vec4),
    bed_change: wp.array(dtype=wp.float64),
):
    """Load one column. A column under no track has no area, the right track a negative one."""
    dx, dt, modulus, hardening = bed.dx, bed.dt, bed.modulus, bed.hardening
    n = bed.height.shape[1]
    previous = history[w, at[0], at[1]]
    h = bed.height[w, ix, iy]
    c = bed.compaction[w, ix, iy]
    history[w, at[0], at[1]] = wp.vec4()
    centre, q, normal, forward, lateral = f.centre, f.q, f.normal, f.forward, f.lateral
    flip, vertical, horizontal = f.flip, f.vertical, f.horizontal
    up = flip * normal
    mid = 0.5 * TRACK_HEIGHT
    x = (float(ix) + 0.5 - 0.5 * float(n)) * dx - centre[0]
    y = (float(iy) + 0.5 - 0.5 * float(n)) * dx - centre[1]
    r = wp.vec3(x, y, h - centre[2])
    local = _unrotate(q, r, True)
    offset = local[1] - wp.sign(local[1]) * (0.5 * GAUGE)
    t = wp.clamp(0.5 + (0.5 * SHOE_WIDTH - wp.abs(offset)) / dx, 0.0, 1.0)
    if t <= 0.0:
        return _Cell()
    cover = t * t * (3.0 - 2.0 * t)
    gradient = -wp.sign(offset) * 6.0 * t * (1.0 - t) / dx
    below = (mid - local[2]) * flip
    depth = mid - below
    if depth <= 0.0:
        return _Cell()
    axis = up
    drop = 0.0
    along = local[0] - wp.clamp(local[0], -TUMBLER, TUMBLER)
    radial = along * forward - below * up
    if along != 0.0 and radial[2] <= 0.0:
        depth = mid - wp.length(radial)
        axis = -wp.normalize(radial)
    else:
        projection = dot(r - mid * normal, horizontal)
        end = mid + TUMBLER * wp.dot(forward, horizontal) - wp.abs(projection)
        if end < depth:
            depth = end
            axis = -wp.sign(projection) * horizontal
            end_centre = mid * normal + wp.sign(projection) * TUMBLER * forward
            drop = wp.dot(r - end_centre, vertical) / vertical[2]
    if depth <= 0.0:
        return _Cell()
    excess = modulus * depth * axis[2] - (bed.yield_pressure + hardening * c)
    flow = cover * dt / (0.025 + cover * dt)
    limit = wp.max(0.0, 0.1 * wp.min(_DEPTH, _DEPTH + h + c) - c)
    stiffness = modulus * axis[2] * axis[2] + hardening
    sink = wp.clamp(flow * excess / stiffness, 0.0, limit)
    surface = h - sink
    bed.height[w, ix, iy] = surface
    packed = c + (h - surface)
    bed.compaction[w, ix, iy] = packed
    settled = wp.float64(surface) - wp.float64(h)
    settled += wp.float64(packed) - wp.float64(c)
    if bed_change and settled != wp.float64(0.0):
        wp.atomic_add(bed_change, w, settled)
    depth -= sink * axis[2]
    tangent = wp.cross(lateral, axis)
    edge = 0.5 * modulus * depth * depth * dx * dx * gradient * lateral
    moment = wp.cross(r, edge)
    r[2] -= drop + sink
    r -= depth * axis
    speed = f.linear + wp.cross(f.omega, r)
    pressure = wp.max(0.0, modulus * depth - _DAMPING * wp.dot(speed, axis))
    index = wp.where(local[1] > 0.0, 0, 1)
    belt = wp.where(index == 0, f.belt[0], f.belt[1])
    slip = speed - wp.dot(speed, axis) * axis - belt * tangent
    key = wp.sign(local[1]) * float(ix * n + iy + 1)
    stretch = wp.vec3()
    if previous[3] == key:
        stretch = wp.vec3(previous[0], previous[1], previous[2])
        stretch -= dot(stretch, axis) * axis
    weight = wp.sqrt(cover)
    k = 0.5 * modulus
    limit = wp.where(pressure > 0.0, bed.friction * pressure + bed.cohesion, 0.0)
    stretch = _bounded(stretch + dt * weight * slip, weight * limit / k)
    history[w, at[0], at[1]] = wp.vec4(stretch[0], stretch[1], stretch[2], key)
    shear = -_bounded(k / weight * stretch + _SHEAR_DAMPING * slip, limit)
    area = cover * dx * dx
    force = area * (shear + pressure * axis)
    cell = _Cell()
    wrench = wp.spatial_vector(moment + wp.cross(r, force), edge + force)
    for j in range(6):
        cell[j] = wrench[j]
    cell[6] = wp.where(index == 0, area, -area)
    cell[7] = wp.dot(shear, tangent)
    return cell


@wp.kernel
def _support(
    bed: _Bed,
    pose: wp.array2d(dtype=wp.transform),
    velocity: wp.array2d(dtype=wp.spatial_vector),
    v: wp.array2d(dtype=float),
    history: wp.array3d(dtype=wp.vec4),
    used: wp.array3d(dtype=wp.int8),
    near: wp.array3d(dtype=int),
    todo: wp.array2d(dtype=int),
    count: wp.array(dtype=int),
    cells: wp.array2d(dtype=_Cell),
    bed_change: wp.array(dtype=wp.float64),
    loads: wp.array2d(dtype=float),
    forces: wp.array2d(dtype=float),
):
    """Share a site's columns between lanes. Sums run along each row and then over the rows."""
    w, lane = wp.tid()
    lanes = wp.block_dim()
    held = wp.tile_empty(shape=_HELD_COUNT, dtype=float, storage="shared")
    n, span, strips = bed.height.shape[1], used.shape[1], near.shape[2]
    f = _locate(pose[w, 0], velocity[w, 0], bed.dx, n, span)
    belt = wp.vec2()
    for side in range(2):
        for i in range(ROLLERS):
            belt[side] += v[w, 10 + ROLLERS * side + i] * (RADIUS / float(ROLLERS))
    f.belt = belt
    if lane == 0:
        count[w] = 0
    wait_block()
    for k in range(lane, span * strips, lanes):
        row, strip = k // strips, k % strips
        ix, first = f.corner[0] + row, f.corner[1] + strip * _WIDTH
        a, around = (ix % span + span) % span, (first % span + span) % span
        x = (float(ix) + 0.5 - 0.5 * float(n)) * bed.dx - f.centre[0]
        heights = _Strip()
        worn = _Flags()
        for j in range(_WIDTH):
            b = wp.where(around + j < span, around + j, around + j - span)
            heights[j] = bed.height[w, wp.clamp(ix, 0, n - 1), wp.clamp(first + j, 0, n - 1)]
            worn[j] = used[w, a, b]
        solid = ix >= 0 and ix < n and f.vertical[2] > 1.0e-8
        level = f.rest + x * f.by_x
        bits = wp.int32(0)
        found = wp.int32(0)
        for j in range(_WIDTH):
            iy = first + j
            y = (float(iy) + 0.5 - 0.5 * float(n)) * bed.dx - f.centre[1]
            inside = solid and iy >= 0 and iy < n and strip * _WIDTH + j < span
            pressed = inside and not heights[j] <= -_DEPTH
            r = level + y * f.by_y + (heights[j] - f.centre[2]) * f.by_z
            if pressed and _near(f.flip, r, bed.dx):
                bits |= 1 << j
                found += 1
            elif worn[j] != wp.int8(0) and strip * _WIDTH + j < span:
                b = wp.where(around + j < span, around + j, around + j - span)
                used[w, a, b] = wp.int8(0)
                history[w, a, b] = wp.vec4()
        free = wp.int32(0)
        if found > 0:
            free = wp.atomic_add(count, w, found)
        near[w, row, strip] = free * _BITS + bits
        for j in range(_WIDTH):
            if bits & (1 << j):
                todo[w, free] = k * _WIDTH + j
                free += 1
    wait_block()
    for item in range(lane, count[w], lanes):
        k = todo[w, item]
        row, col = k // (strips * _WIDTH), k % (strips * _WIDTH)
        ix, iy = f.corner[0] + row, f.corner[1] + col
        cell = wp.vec2i((ix % span + span) % span, (iy % span + span) % span)
        used[w, cell[0], cell[1]] = wp.int8(1)
        _hold(held, cells, w, item, _press(bed, f, w, ix, iy, cell, history, bed_change))
    wait_block()
    for k in range(lane, 2 * span, lanes):
        row, side = k // 2, k % 2
        carried = _Side()
        for ahead in range(0, strips, 8):
            words = _Words()
            for j in range(8):
                words[j] = near[w, row, wp.min(ahead + j, strips - 1)]
            for strip in range(ahead, wp.min(ahead + 8, strips)):
                word = words[strip - ahead]
                item = word // _BITS
                for j in range(_WIDTH):
                    if word & (1 << j):
                        load = _held(held, cells, w, item)
                        item += 1
                        area = load[6]
                        if area != 0.0 and (area > 0.0) == (side == 0):
                            for i in range(6):
                                carried[i] += load[i]
                            carried[6] = fused(wp.abs(area), load[7], carried[6])
        for i in range(7):
            keep_float(7 * k + i, carried[i])
    wait_block()
    for k in range(lane, 14, lanes):
        total = wp.float32(0.0)
        for row in range(span):
            total += kept_float(14 * row + k)
        keep_float(14 * span + k, total)
    wait_block()
    if lane > 0:
        return
    for side in range(2):
        at = 14 * span + 7 * side
        force = wp.vec3(kept_float(at + 3), kept_float(at + 4), kept_float(at + 5))
        torque = wp.vec3(kept_float(at), kept_float(at + 1), kept_float(at + 2))
        moment = _unrotate(f.q, torque, False)
        loads[w, side] = force[2]
        for j in range(3):
            forces[w, j] += force[j]
            forces[w, j + 3] += moment[j]
        for i in range(ROLLERS):
            forces[w, 10 + ROLLERS * side + i] -= RADIUS * kept_float(at + 6) / float(ROLLERS)


@wp.kernel
def _reset(
    mask: wp.array(dtype=wp.bool),
    history: wp.array3d(dtype=wp.vec4),
    used: wp.array3d(dtype=wp.int8),
):
    w, i, j = wp.tid()
    if mask[w]:
        history[w, i, j] = wp.vec4()
        used[w, i, j] = wp.int8(1)


class Footprint:
    def __init__(self, count, dx, dt, device, soil=SAND):
        radius = math.hypot(TUMBLER + TRACK_HEIGHT / 2, (GAUGE + SHOE_WIDTH) / 2, TRACK_HEIGHT)
        span = 2 * math.ceil(radius / dx + 1) + 1
        self.dx, self.dt = dx, dt
        self.soil = soil
        self.history = wp.zeros((count, span, span), dtype=wp.vec4, device=device)
        self.used = wp.ones((count, span, span), dtype=wp.int8, device=device)
        strips = math.ceil(span / _WIDTH)
        self.near = wp.empty((count, span, strips), dtype=int, device=device)
        self.cells = wp.empty((count, span * span), dtype=_Cell, device=device)
        self.todo = wp.empty((count, span * span), dtype=int, device=device)
        self.listed = wp.empty(count, dtype=int, device=device)
        self.loads = wp.empty((count, 2), dtype=float, device=device)
        self.change = None

    def reset(self, mask=None):
        if mask is None:
            self.history.zero_()
            self.used.fill_(1)
        else:
            mask = np.asarray(mask)
            if mask.shape != (self.history.shape[0],) or mask.dtype != np.bool_:
                raise ValueError("Expected one boolean per world")
            device = self.history.device
            selected = wp.array(mask, dtype=wp.bool, device=device)
            inputs = [selected, self.history, self.used]
            wp.launch(_reset, self.history.shape, inputs, device=device)

    def apply(self, height, compaction, pose, velocity, v, forces):
        soil = self.soil
        bed = _Bed()
        bed.height, bed.compaction, bed.dx, bed.dt = height, compaction, self.dx, self.dt
        bed.modulus, bed.hardening = soil.stiffness, soil.hardening
        bed.yield_pressure, bed.friction = soil.yield_pressure, soil.friction
        bed.cohesion = soil.cohesion
        wp.launch_tiled(
            _support,
            dim=len(self.loads),
            inputs=[
                bed,
                pose,
                velocity,
                v,
                self.history,
                self.used,
                self.near,
                self.todo,
                self.listed,
                self.cells,
                self.change,
                self.loads,
                forces,
            ],
            block_dim=_LANES,
            device=self.loads.device,
        )
