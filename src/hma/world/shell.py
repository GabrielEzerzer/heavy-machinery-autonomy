"""Integrate bearing and drag on bucket steel and move yielding soil ahead or sideways.
The tool pays for any increase in gravitational energy in addition to dissipative drag.
"""

import math
import os
from typing import Any

import numpy as np
import warp as wp

from hma.machine.kinematics import BUCKET_LENGTH
from hma.world import balance
from hma.world.balance import PAYLOAD_CENTRE
from hma.world.cutting import _TOOTH, _WIDTH
from hma.world.footprint import _DAMPING, _DEPTH
from hma.world.material import SAND

wp.set_module_options({"enable_backward": False})

_RUNOUT = 0.3
_MOBILIZED = 0.5
_YIELD_DEPTH = 0.025
_UNITS = 2.0**23
_FLUX = 2.0**36
_CENTRE = wp.vec3(*PAYLOAD_CENTRE)
_CHUNK = 256
_GROUP = 32
_GROUPS = _CHUNK // _GROUP
_BOXES = 4
_PANEL = float(os.environ.get("PANEL", 0.5))
_FACES = float(os.environ.get("FACES", 1))
_LOWEST = float(os.environ.get("LOWEST", 1))
_FORCE = 1
_SOIL = 2
_PARTS = 12 * _GROUP
_TASKS = 2**17
_SIFTS = 2**12
_ROWS = 1024
_POOL = 2**14
_HELD = 1 << 28
_Box = wp.types.matrix(shape=(2, 3), dtype=wp.float32)
_Span = wp.types.matrix(shape=(2, 3), dtype=wp.float32)


@wp.struct
class _Bed:
    dx: float
    dt: float
    reach: float
    height: wp.array3d(dtype=float)
    compaction: wp.array3d(dtype=float)
    points: wp.array(dtype=wp.vec3)
    areas: wp.array(dtype=wp.vec3)
    spans: wp.array(dtype=_Span)
    stored: wp.array2d(dtype=float)
    stiffness: float
    weight: float
    friction: float
    adhesion: float
    cohesion: float
    elastic: float
    flow: wp.array3d(dtype=wp.vec2l)
    depth: wp.array3d(dtype=float)
    relief: wp.array3d(dtype=float)
    out: wp.array3d(dtype=int)
    gain: wp.array3d(dtype=int)
    resistance: wp.array2d(dtype=wp.spatial_vector)
    upper: wp.array(dtype=float)
    active: wp.array(dtype=int)
    moved: wp.array(dtype=int)
    has_stored: wp.array(dtype=int)
    next_stored: wp.array(dtype=int)
    cover: int
    top: wp.array3d(dtype=float)
    wide: wp.array3d(dtype=float)
    chunk_stored: wp.array2d(dtype=int)
    rows: wp.array3d(dtype=wp.vec2i)
    found: wp.array3d(dtype=int)
    packed: wp.array3d(dtype=int)
    near: wp.array(dtype=wp.vec3i)
    listed: wp.array2d(dtype=int)
    kept: wp.array2d(dtype=int)
    base: wp.array2d(dtype=int)
    used: wp.array(dtype=int)
    hits: wp.array(dtype=wp.vec3i)
    force: wp.array(dtype=wp.spatial_vector)
    sweep: wp.array(dtype=wp.spatial_vector)
    scraped: wp.array(dtype=wp.spatial_vector)
    kind: wp.array(dtype=int)
    busy: wp.array(dtype=int)


@wp.struct
class _Motion:
    bucket: wp.transform
    turn: wp.mat33
    fastest: float
    slow: wp.bool
    twist: wp.spatial_vector
    span: wp.vec3
    mouth: wp.vec3
    forward: wp.vec3
    across: wp.vec3
    lip: wp.vec3
    upper: float
    start: wp.vec2i
    width: float
    size: int


@wp.struct
class _Reaction:
    force: wp.spatial_vector
    relief: wp.spatial_vector
    sweep: wp.spatial_vector
    moved: int
    stored: int
    scraped: int


@wp.struct
class _Shove:
    """What a sample does to each cell of its patch."""

    relief: wp.bool
    sweeps: wp.bool
    rate: float
    flux: wp.vec3


@wp.func
def _start(bucket: wp.transform, dx: float, n: int, side: int):
    p = wp.transform_get_translation(bucket)
    return wp.vec2i(
        int(wp.floor(p[0] / dx + 0.5 * float(n))) - side // 2,
        int(wp.floor(p[1] / dx + 0.5 * float(n))) - side // 2,
    )


@wp.func
def _box_min_z(pose: wp.transform, lo: wp.vec3, hi: wp.vec3):
    z = wp.float32(wp.inf)
    for k in range(8):
        pt = wp.vec3(
            lo[0] if (k & 1) == 0 else hi[0],
            lo[1] if (k & 2) == 0 else hi[1],
            lo[2] if (k & 4) == 0 else hi[2],
        )
        z = wp.min(z, wp.transform_point(pose, pt)[2])
    return z


def _triangles(
    model, parts=("shell", "runner", "cheek", "rim", "blade", "cutter", "adapter", "tooth")
):
    prefixes = tuple("bucket_" + part for part in parts)
    for i in np.flatnonzero(model.geom_bodyid == model.body("bucket").id):
        if model.geom(i).name.startswith(prefixes):
            yield balance._triangles(model, model.geom(i))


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


def _panels(points, areas, size):
    """Merge samples into panels that keep their area, centre and spread about it."""
    normal = areas / np.linalg.norm(areas, axis=1)[:, None]
    tooth = points[:, 2] >= BUCKET_LENGTH - _TOOTH
    outer = (areas * (points - np.array(PAYLOAD_CENTRE))).sum(axis=1) > 0
    facing = np.rint(normal * _FACES)
    cell = np.floor(points / size + 0.37)
    _, which = np.unique(np.c_[cell, facing, tooth, outer], axis=0, return_inverse=True)
    which, count = which.ravel(), which.max() + 1
    size = np.linalg.norm(areas, axis=1)

    def total(values):
        return np.stack([np.bincount(which, v, count) for v in values.T], axis=1)

    whole = total(size[:, None])
    centre = total(points * size[:, None]) / whole
    apart = points - centre[which]
    square = (apart[:, :, None] * apart[:, None, :]).reshape(-1, 9)
    square = (total(square * size[:, None]) / whole).reshape(-1, 3, 3)
    values, axes = np.linalg.eigh(square)
    spans = np.sqrt(3 * values[:, 1:].clip(0))[:, :, None] * axes[:, :, 1:].transpose(0, 2, 1)
    order = _halves(centre)
    return centre[order], total(areas)[order], spans[order]


def _halves(points):
    """Order points so that every run of 8 or 32 lies close together."""
    result, parts = [], [np.arange(len(points))]
    while parts:
        part = parts.pop()
        if len(part) <= _GROUP // _BOXES:
            result.append(part)
            continue
        axis = np.ptp(points[part], axis=0).argmax()
        part = part[points[part, axis].argsort(kind="stable")]
        block = _GROUP // _BOXES
        while 2 * block < len(part):
            block *= 2
        parts += part[block:], part[:block]
    return np.concatenate(result)


@wp.func_native("WP_TILE_SYNC();")
def _wait(): ...


@wp.func_native("tile.data(i) = value;")
def _put(tile: Any, i: int, value: Any):
    """Write to block memory without the barrier that comes with an assignment in Warp."""


@wp.func_native("wp::atomic_or(&words.data(i), bits);")
def _mark(words: Any, i: int, bits: wp.uint32): ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
atomicMax((int*)&wp::index(a, w, u, v), __float_as_int(value));
#else
wp::atomic_max(a, w, u, v, value);
#endif
""")
def _raise(a: wp.array3d(dtype=float), w: int, u: int, v: int, value: float):
    """Atomic maximum of floats that are never negative, which order as integers do."""


@wp.kernel
def _look(
    bed: _Bed,
    pose: wp.array2d(dtype=wp.transform),
    velocity: wp.array2d(dtype=wp.spatial_vector),
    motion: wp.array(dtype=_Motion),
    lo: wp.vec3,
    hi: wp.vec3,
):
    """Find the worlds whose bucket may touch soil and the highest column near each cell."""
    w, lane = wp.tid()
    lanes = wp.block_dim()
    peaks = wp.tile_empty(shape=_CHUNK, dtype=float, storage="shared")
    active = wp.int32(0)
    bed.active[w] = 0
    bed.moved[w] = 0
    bed.next_stored[w] = 0
    if bed.busy[w] == 0:
        return
    n, side = bed.height.shape[1], bed.flow.shape[1]
    start = _start(pose[w, 1], bed.dx, n, side)
    peak = wp.float32(-_DEPTH)
    for k in range(lane, side * side, lanes):
        i, j = start[0] + k // side, start[1] + k % side
        if i >= 0 and i < n and j >= 0 and j < n:
            peak = wp.max(peak, bed.height[w, i, j])
    _put(peaks, lane, peak)
    _wait()
    if lane < 16:
        for k in range(lane, lanes, 16):
            peak = wp.max(peak, peaks[k])
    _wait()
    if lane < 16:
        _put(peaks, lane, peak)
    _wait()
    for k in range(wp.min(16, lanes)):
        peak = wp.max(peak, peaks[k])
    if _box_min_z(pose[w, 1], lo, hi) - 1.0e-5 < peak:
        active = 1
    elif bed.has_stored[w] != 0:
        active = 2
    if lane == 0:
        bed.upper[w] = peak
        bed.active[w] = active
        motion[w] = _motion(bed, pose, velocity, w)
    if active != 1:
        return
    for k in range(lane, side * side, lanes):
        i, j = start[0] + k // side, start[1] + k % side
        top = wp.float32(-_DEPTH)
        for r in range(wp.max(0, i - bed.cover), wp.min(n, i + bed.cover + 1)):
            for c in range(wp.max(0, j - bed.cover), wp.min(n, j + bed.cover + 1)):
                top = wp.max(top, bed.height[w, r, c])
        bed.top[w, k // side, k % side] = top
    _wait()
    for k in range(lane, side * side, lanes):
        u, v = k // side, k % side
        top = wp.float32(wp.inf)
        if u > 0 and v > 0 and u < side - 1 and v < side - 1:
            top = bed.top[w, u, v]
            for d in range(9):
                top = wp.max(top, bed.top[w, u + d // 3 - 1, v + d % 3 - 1])
        bed.wide[w, u, v] = top


@wp.func
def _lowest(height: float, up: wp.vec3, box: _Box):
    """The lowest point of a box on the bucket, or a little under it."""
    return height + wp.dot(up, box[0]) - wp.dot(wp.abs(up), box[1]) - 1.0e-5


@wp.func
def _low(m: _Motion, box: _Box):
    height = wp.transform_get_translation(m.bucket)[2]
    return wp.max(-_DEPTH, _lowest(height, m.turn[2], box))


@wp.func
def _nearest(bed: _Bed, m: _Motion, p: wp.vec3):
    """The cell of the window nearest a point."""
    edge = float(bed.height.shape[1] - 1)
    x = wp.clamp(p[0] / bed.dx + 0.5 * edge, 0.0, edge)
    y = wp.clamp(p[1] / bed.dx + 0.5 * edge, 0.0, edge)
    return wp.vec2i(int(x + 0.5), int(y + 0.5)) - m.start


@wp.func
def _buried(bed: _Bed, m: _Motion, box: _Box, w: int):
    """Whether soil under any sample of a box could rise above the box's lowest point."""
    floor = _low(m, box)
    if floor >= m.upper:
        return False
    p = wp.transform_get_translation(m.bucket) + m.turn @ box[0]
    reach = wp.max(wp.dot(wp.abs(m.turn[0]), box[1]), wp.dot(wp.abs(m.turn[1]), box[1]))
    if reach + bed.dt * m.fastest > 0.99 * bed.dx:
        return True
    side = bed.flow.shape[1]
    cell = _nearest(bed, m, p)
    if cell[0] < 0 or cell[0] >= side or cell[1] < 0 or cell[1] >= side:
        return True
    return floor < bed.wide[w, cell[0], cell[1]]


@wp.func
def _mean(depth: float, e: float):
    """Mean over a panel of the depth of its steel below a level, where only soil counts."""
    if depth >= e:
        return depth
    under = wp.max(0.0, depth + e)
    return under * under / (4.0 * e)


@wp.func
def _patch(h: float, floor: float, e: float, stiffness: float, drag_limit: float):
    middle = h - floor
    depth = _mean(middle, e)
    return wp.vec4(
        depth,
        wp.clamp((middle + e) / (2.0 * e), 0.0, 1.0),
        _mean(middle - _YIELD_DEPTH, e),
        stiffness * (depth - _mean(middle - drag_limit / stiffness, e)),
    )


@wp.func
def _half(up: wp.vec3, span: _Span):
    """Half the height of a panel."""
    return wp.max(1.0e-5, wp.length(span @ up))


@wp.func
def _cover(cell: int, centre: float, width: float):
    return wp.clamp(0.5 * (1.0 + width) - wp.abs(float(cell) - centre), 0.0, 1.0)


@wp.func
def _place(bed: _Bed, m: _Motion, r: wp.vec3, speed: wp.vec3):
    """The row, column and height a sample meets the soil at, at most one cell ahead of it."""
    half = 0.5 * float(bed.height.shape[1] - 1)
    motion = bed.dt * wp.vec3(speed[0], speed[1], 0.0)
    if not m.slow:
        motion = motion * (bed.dx / wp.max(bed.dx, wp.length(motion)))
    p = wp.transform_get_translation(m.bucket) + r + motion
    return wp.vec3(p[0] / bed.dx + half, p[1] / bed.dx + half, p[2])


@wp.func
def _off(bed: _Bed, at: wp.vec3):
    edge = float(bed.height.shape[1]) - 0.5
    return at[0] < -0.5 or at[0] >= edge or at[1] < -0.5 or at[1] >= edge


@wp.func
def _shove(bed: _Bed, w: int, u: int, v: int, weight: float, contact: float, p: _Shove):
    """Move soil in one cell of a sample's patch."""
    if p.relief and contact > _YIELD_DEPTH:
        exposure = wp.min(1.0, weight * contact / _YIELD_DEPTH)
        fraction = wp.min(1.0, p.rate * exposure)
        amount = fraction * (contact - _YIELD_DEPTH)
        if amount > bed.relief[w, u, v]:
            _raise(bed.relief, w, u, v, amount)
    if p.sweeps:
        moved = p.flux * weight
        cell = wp.vec2l(wp.int64(wp.round(moved[0])), wp.int64(wp.round(moved[1])))
        if cell[0] != wp.int64(0) or cell[1] != wp.int64(0):
            wp.atomic_add(bed.flow, w, u, v, cell)
        if contact > bed.depth[w, u, v]:
            _raise(bed.depth, w, u, v, contact)


@wp.func
def _react(bed: _Bed, m: _Motion, w: int, k: int, width: float, size: int, part: int):
    """What a sample feels, what it does to the soil, or both."""
    out = _Reaction()
    bucket, twist, start = m.bucket, m.twist, m.start
    origin = wp.transform_get_translation(bucket)
    n = bed.height.shape[1]
    r = wp.transform_vector(bucket, bed.points[k])
    energy = wp.float32(0.0)
    if (part & _FORCE) != 0:
        energy = bed.stored[w, k]
        if energy != 0.0:
            bed.stored[w, k] = 0.0
    e = _half(m.turn[2], bed.spans[k])
    if origin[2] + r[2] - e >= m.upper:
        return out
    speed = wp.spatial_bottom(twist) + wp.cross(wp.spatial_top(twist), r)
    at = _place(bed, m, r, speed)
    if _off(bed, at):
        return out
    x = wp.clamp(at[0], 0.0, float(n - 1))
    y = wp.clamp(at[1], 0.0, float(n - 1))
    floor = wp.max(-_DEPTH, at[2])
    left = int(wp.floor(x - 0.5 * (width - 1.0)))
    back = int(wp.floor(y - 0.5 * (width - 1.0)))
    horizontal = wp.vec3(speed[0], speed[1], 0.0)
    tooth = bed.points[k][2] >= BUCKET_LENGTH - _TOOTH
    drawing = wp.dot(horizontal, m.forward) * wp.dot(m.mouth, m.forward) > 0.0
    push = horizontal
    if tooth or (drawing and at[2] >= m.lip[2] + bed.points[k][1] * m.span[2]):
        push = wp.dot(horizontal, m.across) * m.across
    sliding = push if tooth and drawing else horizontal
    drag_limit = _DAMPING * wp.length(sliding)
    patch = wp.vec4()
    low = wp.float32(0.0)
    across = wp.vec2()
    along = wp.vec2()
    near = wp.vec4()
    if size == 2:
        across = wp.vec2(_cover(left, x, width), _cover(left + 1, x, width))
        along = wp.vec2(_cover(back, y, width), _cover(back + 1, y, width))
        right, front = wp.min(left + 1, n - 1), wp.min(back + 1, n - 1)
        near[0] = bed.height[w, left, back]
        near[1] = bed.height[w, right, back]
        near[2] = bed.height[w, left, front]
        near[3] = bed.height[w, right, front]
        low = near[int(x + 0.5) - left + 2 * (int(y + 0.5) - back)]
    else:
        low = bed.height[w, int(x + 0.5), int(y + 0.5)]
    if low <= -_DEPTH:
        return out
    if size == 2:
        for c in range(4):
            if across[c % 2] > 0.0 and along[c // 2] > 0.0:
                low = wp.min(low, near[c])
            weight = across[c % 2] * along[c // 2]
            patch += weight * _patch(near[c], floor, e, bed.stiffness, drag_limit)
    for dc in range(0 if size == 2 else size):
        col = back + dc
        wy = _cover(col, y, width)
        if wy <= 0.0 or col < 0 or col >= n:
            continue
        for dr in range(size):
            row = left + dr
            wx = _cover(row, x, width)
            if wx <= 0.0 or row < 0 or row >= n:
                continue
            z = bed.height[w, row, col]
            low = wp.min(low, z)
            patch += (wx * wy) * _patch(z, floor, e, bed.stiffness, drag_limit)
    patch = patch / (width * width)
    if patch[1] <= 0.0:
        return out
    depth = patch[0] / patch[1]
    steel = wp.transform_vector(bucket, bed.areas[k])
    area = steel * patch[1]
    sweep = wp.dot(area, push)
    outer = wp.dot(bed.areas[k], bed.points[k] - _CENTRE) > 0.0
    behind = wp.dot(m.lip - (origin + r), m.forward) * wp.sign(wp.dot(m.mouth, m.forward))
    wall = behind > _TOOTH and low <= floor + _YIELD_DEPTH
    scrape = horizontal if wall else push
    relief = not tooth and patch[0] > _YIELD_DEPTH and wp.length(scrape) > 0.0
    if outer and (relief or sweep > 0.0):
        out.moved = 1
    if out.moved != 0 and (part & _SOIL) != 0:
        rate = 4.0 * bed.dt * wp.length(scrape) / (width * bed.dx)
        if relief and patch[2] > 0.0:
            rate = wp.min(rate, (patch[0] - _YIELD_DEPTH) / patch[2])
        travel = wp.normalize(push)
        volume = sweep * bed.dt / (width * width * patch[1])
        shove = _Shove()
        shove.relief = relief
        shove.sweeps = sweep > 0.0
        shove.rate = rate
        shove.flux = travel * (volume / (bed.dx * bed.dx) * _FLUX)
        u, v = left - start[0], back - start[1]
        if size == 2:
            for c in range(4):
                contact = near[c] - floor + _LOWEST * e
                if across[c % 2] > 0.0 and along[c // 2] > 0.0 and contact > 0.0:
                    weight = across[c % 2] * along[c // 2]
                    _shove(bed, w, u + c % 2, v + c // 2, weight, contact, shove)
        else:
            for dc in range(size):
                wy = _cover(back + dc, y, width)
                if wy <= 0.0 or back + dc < 0 or back + dc >= n:
                    continue
                for dr in range(size):
                    wx = _cover(left + dr, x, width)
                    if wx <= 0.0 or left + dr < 0 or left + dr >= n:
                        continue
                    contact = bed.height[w, left + dr, back + dc] - floor + _LOWEST * e
                    if contact > 0.0:
                        _shove(bed, w, u + dr, v + dc, wx * wy, contact, shove)
        if relief:
            face = (wp.length(area) / wp.max(0.01, wp.length(scrape))) * scrape
            out.relief = wp.spatial_vector(wp.cross(r, face), face)
            out.scraped = 1
        if sweep > 0.0:
            face = (sweep / wp.max(0.01, wp.length(push))) * travel
            out.sweep = wp.spatial_vector(wp.cross(r, face), face)
    if (part & _FORCE) != 0:
        down = wp.max(0.0, -area[2])
        dz = bed.dt * speed[2]
        remaining = wp.max(0.0, depth - dz)
        load = down * wp.max(0.0, bed.stiffness * remaining - _DAMPING * speed[2])
        rebound = wp.min(remaining, bed.elastic)
        if dz > 0.0:
            load = wp.min(load, wp.min(energy / dz, down * bed.stiffness * rebound))
        capacity = 0.5 * bed.stiffness * down * rebound * rebound
        work = wp.min(load, down * bed.stiffness * remaining) * dz
        new_stored = wp.clamp(energy - work, 0.0, capacity)
        if new_stored != 0.0:
            bed.stored[w, k] = new_stored
            bed.chunk_stored[w, k // _GROUP] = 1
            out.stored = 1
        breakout = wp.max(0.0, area[2]) * bed.cohesion
        breakout += down * bed.adhesion
        load_up = load - breakout * wp.clamp(speed[2] / 0.05, 0.0, 1.0)
        if dz >= 0.0:
            load_up -= wp.max(0.0, area[2]) * bed.weight * depth
        shear = (bed.friction * load / wp.max(0.05, wp.length(horizontal))) * horizontal
        direction = sliding / wp.max(0.01, wp.length(sliding))
        drag = patch[3] * wp.max(0.0, wp.dot(steel, direction))
        force = wp.vec3(0.0, 0.0, load_up) - drag * direction - shear
        out.force = wp.spatial_vector(wp.cross(r, force), force)
    return out


@wp.func
def _motion(
    bed: _Bed,
    pose: wp.array2d(dtype=wp.transform),
    velocity: wp.array2d(dtype=wp.spatial_vector),
    w: int,
):
    m = _Motion()
    m.bucket = pose[w, 1]
    m.twist = velocity[w, 1]
    m.turn = wp.quat_to_matrix(wp.transform_get_rotation(m.bucket))
    m.fastest = (
        wp.length(wp.spatial_bottom(m.twist)) + wp.length(wp.spatial_top(m.twist)) * bed.reach
    )
    m.upper = bed.upper[w]
    m.mouth = wp.transform_vector(m.bucket, wp.vec3(1.0, 0.0, 0.0))
    m.span = wp.transform_vector(m.bucket, wp.vec3(0.0, 1.0, 0.0))
    m.forward = wp.normalize(wp.vec3(m.span[1], -m.span[0], 0.0))
    m.across = wp.vec3(-m.forward[1], m.forward[0], 0.0)
    m.lip = wp.transform_point(m.bucket, wp.vec3(0.0, 0.0, BUCKET_LENGTH))
    m.start = _start(m.bucket, bed.dx, bed.height.shape[1], bed.flow.shape[1])
    m.width = wp.max(1.0, 2.0 * _YIELD_DEPTH / bed.dx)
    m.size = int(wp.ceil(m.width)) + 1
    m.slow = 0.5 * m.width + bed.dt * m.fastest / bed.dx < float(bed.cover) - 0.01
    return m


@wp.func
def _list(
    bed: _Bed,
    m: _Motion,
    groups: wp.array(dtype=_Box),
    boxes: wp.array(dtype=_Box),
    words: Any,
    w: int,
    g: int,
    lane: int,
):
    """List in order the groups that may touch soil, by box, or that still hold energy."""
    lanes = wp.block_dim()
    count = wp.int32(0)
    for first in range(0, bed.rows.shape[2], lanes):
        if lane < 8:
            _put(words, lane, wp.uint32(0))
        _wait()
        c = first + lane
        k = c * _GROUPS + g
        near = wp.int32(0)
        if k < groups.shape[0]:
            if bed.active[w] == 1 and _low(m, groups[k]) < m.upper:
                for box in range(k * _BOXES, wp.min((k + 1) * _BOXES, boxes.shape[0])):
                    if _buried(bed, m, boxes[box], w):
                        near |= 1 << (box % _BOXES)
            if bed.chunk_stored[w, k] != 0:
                bed.chunk_stored[w, k] = 0
                near |= _HELD
        bit = wp.uint32(1) << wp.uint32(lane % 32)
        if near != 0:
            _mark(words, lane // 32, bit)
        _wait()
        before = wp.int32(0)
        found = wp.int32(0)
        for word in range((lanes + 31) // 32):
            bits = words[word]
            found += int(wp.bit_count(bits))
            if word < lane // 32:
                before += int(wp.bit_count(bits))
            elif word == lane // 32:
                before += int(wp.bit_count(bits & (bit - wp.uint32(1))))
        if near != 0:
            bed.rows[w, g, count + before] = wp.vec2i(c, near)
        count += found
        _wait()
    return count


@wp.func
def _screen(bed: _Bed, m: _Motion, w: int, k: int, near: int):
    """Whether a sample may be under some column near it or holds energy to give back.

    A sample touches columns less than half a patch and half a cell away, so while a step moves it
    less than what is left of the highest column's reach, the cell it starts in will do.
    """
    if (near & _HELD) != 0:
        if bed.active[w] == 2:
            bed.stored[w, k] = 0.0
            return False
        if bed.stored[w, k] != 0.0:
            return True
    if (near & (1 << (k % _GROUP * _BOXES // _GROUP))) == 0:
        return False
    p = wp.transform_get_translation(m.bucket) + m.turn @ bed.points[k]
    floor = wp.max(-_DEPTH, p[2] - _half(m.turn[2], bed.spans[k]) - 1.0e-5)
    if floor >= m.upper:
        return False
    side = bed.flow.shape[1]
    cell = _nearest(bed, m, p)
    if cell[0] < 0 or cell[0] >= side or cell[1] < 0 or cell[1] >= side:
        return True
    if m.slow:
        return floor < bed.top[w, cell[0], cell[1]]
    return floor < bed.wide[w, cell[0], cell[1]]


@wp.func
def _bit(i: int):
    return wp.uint32(1) << wp.uint32(i)


@wp.func_native("""
#if defined(__CUDA_ARCH__)
return __ballot_sync(0xffffffffu, bits != 0u);
#else
return bits;
#endif
""")
def _vote(bits: wp.uint32) -> wp.uint32:
    """The bits of all lanes of a warp, each of which may set its own."""
    ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
return __shfl_sync(0xffffffffu, value, 0);
#else
return value;
#endif
""")
def _first(value: int) -> int:
    """What the first lane of a warp holds."""
    ...


@wp.kernel
def _near(
    bed: _Bed,
    motion: wp.array(dtype=_Motion),
    groups: wp.array(dtype=_Box),
    boxes: wp.array(dtype=_Box),
):
    """List the groups of samples that may be in soil, by site and for the whole batch."""
    w, g, lane = wp.tid()
    if bed.active[w] == 0:
        if lane == 0:
            bed.listed[w, g] = 0
        return
    words = wp.tile_empty(shape=_GROUPS, dtype=wp.uint32, storage="shared")
    start = wp.tile_empty(shape=1, dtype=int, storage="shared")
    count = _list(bed, motion[w], groups, boxes, words, w, g, lane)
    if lane == 0:
        bed.listed[w, g] = count
        bed.base[w, g] = 0
        _put(start, 0, wp.atomic_add(bed.used, 2, count))
    _wait()
    for row in range(lane, count, wp.block_dim()):
        bed.near[start[0] + row] = wp.vec3i(w, g, row)


@wp.kernel
def _sift(bed: _Bed, motion: wp.array(dtype=_Motion), warps: int):
    """List the samples of those groups that may be in soil, a warp for each group."""
    warp, lane = wp.tid()
    for item in range(warp, bed.used[2], warps):
        at = bed.near[item]
        w, g, row = at[0], at[1], at[2]
        near = bed.rows[w, g, row]
        mine = wp.uint32(0)
        for i in range(lane, _GROUP, wp.block_dim()):
            k = near[0] * _CHUNK + g * _GROUP + i
            if k < bed.points.shape[0] and _screen(bed, motion[w], w, k, near[1]):
                mine |= _bit(i)
        bits = _vote(mine)
        if lane == 0:
            bed.found[w, g, row] = int(bits)
        if bed.hits.shape[0] == 0 or bits == wp.uint32(0):
            continue
        start = wp.int32(0)
        if lane == 0:
            start = wp.atomic_add(bed.used, 0, int(wp.bit_count(bits)))
        start = _first(start)
        if mine != wp.uint32(0):
            place = start + int(wp.bit_count(bits & (mine - wp.uint32(1))))
            if place < bed.hits.shape[0]:
                bed.hits[place] = wp.vec3i(w, near[0] * _CHUNK + g * _GROUP + lane, row)
            else:
                bed.base[w, g] = -1


@wp.kernel
def _rank(bed: _Bed):
    """Give every group with a sample in soil its place in the order of its site."""
    w, g, lane = wp.tid()
    if bed.active[w] != 1:
        return
    lanes = wp.block_dim()
    words = wp.tile_empty(shape=_GROUPS, dtype=wp.uint32, storage="shared")
    kept = wp.int32(0)
    for first in range(0, bed.listed[w, g], lanes):
        if lane < _GROUPS:
            _put(words, lane, wp.uint32(0))
        _wait()
        row = first + lane
        bits = wp.int32(0)
        if row < bed.listed[w, g]:
            bits = bed.found[w, g, row]
        if bits != 0:
            _mark(words, lane // 32, _bit(lane % 32))
        _wait()
        before = wp.int32(kept)
        for word in range((lanes + 31) // 32):
            count = int(wp.bit_count(words[word]))
            kept += count
            if word < lane // 32:
                before += count
            elif word == lane // 32:
                before += int(wp.bit_count(words[word] & (_bit(lane % 32) - wp.uint32(1))))
        if bits != 0:
            bed.rows[w, g, row] = wp.vec2i(bed.rows[w, g, row][0], before)
            bed.packed[w, g, before] = bits
        _wait()
    if lane == 0:
        base = wp.int32(-1)
        if bed.hits.shape[0] > 0 and bed.base[w, g] == 0:
            base = wp.atomic_add(bed.used, 1, kept)
            if (base + kept) * _GROUP > bed.force.shape[0]:
                base = -1
        bed.kept[w, g] = kept
        bed.base[w, g] = base


@wp.func
def _react_narrow(bed: _Bed, m: _Motion, w: int, k: int, part: int):
    return _react(bed, m, w, k, 1.0, 2, part)


@wp.func
def _react_wide(bed: _Bed, m: _Motion, w: int, k: int, part: int):
    return _react(bed, m, w, k, m.width, m.size, part)


@wp.func
def _note(bed: _Bed, w: int, out: _Reaction):
    if out.moved != 0:
        bed.moved[w] = 1
    if out.stored != 0:
        bed.next_stored[w] = 1


@wp.func
def _slot(bed: _Bed, hit: wp.vec3i):
    """Where a listed sample's reaction goes, or less than zero if its group found no place."""
    w, g = hit[0], hit[1] % _CHUNK // _GROUP
    base = bed.base[w, g]
    return wp.where(base < 0, -1, (base + bed.rows[w, g, hit[2]][1]) * _GROUP + hit[1] % _GROUP)


def _passes(react):
    """The kernels for one width of patch, so that the common one stays within 64 registers."""

    @wp.kernel
    def _touch(bed: _Bed, motion: wp.array(dtype=_Motion), lanes: int):
        """Work out what the listed samples of all worlds feel, side by side."""
        for item in range(wp.tid(), wp.min(bed.used[0], bed.hits.shape[0]), lanes):
            hit = bed.hits[item]
            slot = _slot(bed, hit)
            if slot >= 0:
                out = react(bed, motion[hit[0]], hit[0], hit[1], _FORCE)
                bed.force[slot] = out.force
                bed.kind[slot] = out.moved
                _note(bed, hit[0], out)

    @wp.kernel
    def _plough(bed: _Bed, motion: wp.array(dtype=_Motion), lanes: int):
        """Move soil with the listed samples that do."""
        for item in range(wp.tid(), wp.min(bed.used[0], bed.hits.shape[0]), lanes):
            hit = bed.hits[item]
            slot = _slot(bed, hit)
            if slot >= 0 and bed.kind[slot] != 0:
                out = react(bed, motion[hit[0]], hit[0], hit[1], _SOIL)
                bed.sweep[slot] = out.sweep
                if out.scraped != 0:
                    bed.kind[slot] = 3
                    bed.scraped[slot] = out.relief

    return _touch, _plough


_NARROW, _WIDE = _passes(_react_narrow), _passes(_react_wide)


@wp.kernel
def _add(bed: _Bed, partial: wp.array2d(dtype=wp.spatial_vector)):
    """Add what the samples of 32 lanes felt in the order the processor does, 8 at a time."""
    w, g, lane = wp.tid()
    base = bed.base[w, g]
    if bed.active[w] != 1 or base < 0:
        return
    felt = wp.tile_empty(shape=(12, _CHUNK), dtype=float, storage="shared")
    sums = wp.tile_empty(shape=_PARTS, dtype=float, storage="shared")
    words = wp.tile_empty(shape=1, dtype=wp.uint32, storage="shared")
    row, i = lane // _GROUP, lane % _GROUP
    kept = bed.kept[w, g]
    for part in range(lane, _PARTS, _CHUNK):
        _put(sums, part, 0.0)
    _wait()
    for first in range(0, kept, _GROUPS):
        if lane == 0:
            _put(words, 0, wp.uint32(0))
        _wait()
        slot = (base + first + row) * _GROUP + i
        force = wp.spatial_vector()
        sweep = wp.spatial_vector()
        if first + row < kept:
            if (wp.uint32(bed.packed[w, g, first + row]) & _bit(i)) != wp.uint32(0):
                force = bed.force[slot]
                kind = bed.kind[slot]
                if (kind & 1) != 0:
                    sweep = bed.sweep[slot]
                if (kind & 2) != 0:
                    _mark(words, 0, wp.uint32(1))
            else:
                bed.kind[slot] = 0
        for axis in range(6):
            _put(felt, axis * _CHUNK + lane, force[axis])
            _put(felt, (6 + axis) * _CHUNK + lane, sweep[axis])
        _wait()
        scraped = words[0] != wp.uint32(0)
        for part in range(lane, _PARTS, _CHUNK):
            axis, column = part // _GROUP, part % _GROUP
            value = wp.float32(sums[part])
            for r in range(first, wp.min(first + _GROUPS, kept)):
                if scraped and axis >= 6:
                    spot = (base + r) * _GROUP + column
                    if (bed.kind[spot] & 2) != 0:
                        value += bed.scraped[spot][axis - 6]
                value += felt[axis, (r - first) * _GROUP + column]
            _put(sums, part, value)
        _wait()
    if row == 0:
        force = wp.spatial_vector()
        sweep = wp.spatial_vector()
        for axis in range(6):
            force[axis] = sums[axis * _GROUP + i]
            sweep[axis] = sums[(6 + axis) * _GROUP + i]
        partial[w, g * _GROUP + i] = force
        bed.resistance[w, g * _GROUP + i] = sweep


@wp.kernel
def _alone(
    bed: _Bed, motion: wp.array(dtype=_Motion), partial: wp.array2d(dtype=wp.spatial_vector)
):
    """Work out a lane's samples one after another, on the processor or if they found no place."""
    w, lane = wp.tid()
    g, i = lane // _GROUP, lane % _GROUP
    if bed.active[w] != 1 or bed.base[w, g] >= 0:
        return
    m = motion[w]
    force = wp.spatial_vector()
    sweep = wp.spatial_vector()
    for row in range(bed.listed[w, g]):
        if (wp.uint32(bed.found[w, g, row]) & _bit(i)) == wp.uint32(0):
            continue
        k = bed.rows[w, g, row][0] * _CHUNK + lane
        out = _Reaction()
        if m.size == 2:
            out = _react_narrow(bed, m, w, k, _FORCE | _SOIL)
        else:
            out = _react_wide(bed, m, w, k, _FORCE | _SOIL)
        force += out.force
        if out.scraped != 0:
            sweep += out.relief
        sweep += out.sweep
        _note(bed, w, out)
    partial[w, lane] = force
    bed.resistance[w, lane] = sweep


@wp.func
def _push(bed: _Bed, pose: wp.array2d(dtype=wp.transform), w: int, u: int, v: int):
    flow = bed.flow[w, u, v]
    move = wp.vec2(float(flow[0]), float(flow[1])) / _FLUX
    bed.out[w, u, v] = 0
    relief = bed.relief[w, u, v]
    if wp.length_sq(move) == 0.0 and relief == 0.0:
        return
    n = bed.height.shape[1]
    start = _start(pose[w, 1], bed.dx, n, bed.flow.shape[1])
    i, j = start[0] + u, start[1] + v
    h, c = bed.height[w, i, j], bed.compaction[w, i, j]
    depth = wp.min(_MOBILIZED * wp.length(move), bed.depth[w, u, v])
    offset = wp.normalize(move) * (_RUNOUT / bed.dx)
    if relief > depth:
        depth = relief
        bucket = pose[w, 1]
        centre = wp.transform_get_translation(bucket)
        span = wp.transform_vector(bucket, wp.vec3(0.0, 1.0, 0.0))
        side = wp.normalize(wp.vec2(span[0], span[1]))
        mid = 0.5 * float(n - 1)
        r = wp.vec2((float(i) - mid) * bed.dx - centre[0], (float(j) - mid) * bed.dx - centre[1])
        lateral = wp.dot(side, r)
        runout = _RUNOUT + 0.5 * wp.max(0.0, 0.5 * _WIDTH - wp.abs(lateral))
        offset = side * (runout / bed.dx if lateral >= 0.0 else -runout / bed.dx)
    units = int(wp.floor(depth * (1.0 + c / (_DEPTH + h)) * _UNITS))
    a, b = int(wp.floor(offset[0])), int(wp.floor(offset[1]))
    x, y = offset[0] - float(a), offset[1] - float(b)
    sent = wp.int32(0)
    for k in range(4):
        di, dj = a + k % 2, b + k // 2
        if i + di < 0 or i + di >= n or j + dj < 0 or j + dj >= n:
            continue
        weight = (x if k % 2 == 1 else 1.0 - x) * (y if k >= 2 else 1.0 - y)
        amount = wp.min(units - sent, int(wp.round(weight * float(units))))
        if amount > 0:
            wp.atomic_add(bed.gain, w, u + di, v + dj, amount)
            sent += amount
    bed.out[w, u, v] = sent


@wp.func
def _commit(
    bed: _Bed,
    pose: wp.array2d(dtype=wp.transform),
    bed_change: wp.array(dtype=wp.float64),
    w: int,
    lane: int,
):
    pushed = wp.float64(0.0)
    side = bed.flow.shape[1]
    start = _start(pose[w, 1], bed.dx, bed.height.shape[1], side)
    rise = wp.float32(0.0)
    for k in range(lane, side * side, _CHUNK):
        u, v = k // side, k % side
        gain = wp.int32(bed.gain[w, u, v])
        loss = wp.int32(bed.out[w, u, v])
        bed.flow[w, u, v] = wp.vec2l(wp.int64(0), wp.int64(0))
        bed.depth[w, u, v] = 0.0
        bed.relief[w, u, v] = 0.0
        bed.gain[w, u, v] = 0
        bed.out[w, u, v] = 0
        if gain == 0 and loss == 0:
            continue
        i, j = start[0] + u, start[1] + v
        h = bed.height[w, i, j]
        c = bed.compaction[w, i, j]
        released = 0.0
        if loss > 0:
            released = wp.min(c, wp.round(float(loss) * c / (_DEPTH + h + c)) / _UNITS)
        dm = float(gain - loss) / _UNITS
        dh = dm + released
        rise += 0.5 * (dm * (2.0 * h + dm) + released * (_DEPTH + h + dm) + dh * c)
        bed.height[w, i, j] = wp.max(-_DEPTH, h + dh)
        bed.compaction[w, i, j] = c - released
        pushed += wp.float64(bed.height[w, i, j]) - wp.float64(h)
        pushed += wp.float64(bed.compaction[w, i, j]) - wp.float64(c)
    if bed_change and pushed != wp.float64(0.0):
        wp.atomic_add(bed_change, w, pushed)
    return bed.weight * bed.dx * bed.dx * rise


@wp.kernel
def _yield(
    bed: _Bed,
    pose: wp.array2d(dtype=wp.transform),
    bed_change: wp.array(dtype=wp.float64),
    partial: wp.array2d(dtype=wp.spatial_vector),
    wrench: wp.array2d(dtype=wp.spatial_vector),
    velocity: wp.array2d(dtype=wp.spatial_vector),
):
    """Move the soil the bucket pushed and add up what it felt, lane after lane."""
    w, lane = wp.tid()
    lanes, side = wp.block_dim(), bed.flow.shape[1]
    if lane == 0:
        bed.has_stored[w] = bed.next_stored[w]
    if bed.active[w] != 1:
        return
    moved = bed.moved[w] != 0
    parts = wp.tile_empty(shape=(13, _CHUNK), dtype=float, storage="shared")
    sums = wp.tile_empty(shape=13, dtype=float, storage="shared")
    if moved:
        for k in range(lane, side * side, lanes):
            _push(bed, pose, w, k // side, k % side)
        _wait()
        for k in range(lane, _CHUNK, lanes):
            _put(parts, 12 * _CHUNK + k, _commit(bed, pose, bed_change, w, k))
            for axis in range(6):
                _put(parts, (6 + axis) * _CHUNK + k, bed.resistance[w, k][axis])
    for k in range(lane, _CHUNK, lanes):
        for axis in range(6):
            _put(parts, axis * _CHUNK + k, partial[w, k][axis])
    _wait()
    for part in range(lane, 13 if moved else 6, lanes):
        value = wp.float32(0.0)
        for k in range(_CHUNK):
            value += parts[part, k]
        _put(sums, part, value)
    _wait()
    if lane != 0:
        return
    total = wp.spatial_vector(sums[0], sums[1], sums[2], sums[3], sums[4], sums[5])
    if moved:
        resistance = wp.spatial_vector(sums[6], sums[7], sums[8], sums[9], sums[10], sums[11])
        volume = bed.dt * wp.dot(resistance, velocity[w, 1])
        if sums[12] > 0.0 and volume > 0.0:
            total -= (sums[12] / volume) * resistance
    wrench[w, 1] += total


@wp.kernel
def _reset(
    mask: wp.array(dtype=wp.bool),
    stored: wp.array2d(dtype=float),
    has_stored: wp.array(dtype=int),
    chunk_stored: wp.array2d(dtype=int),
):
    w, c = wp.tid()
    count = wp.int32(0)
    for k in range(c * _GROUP, wp.min((c + 1) * _GROUP, stored.shape[1])):
        if mask[w]:
            stored[w, k] = 0.0
        elif stored[w, k] != 0.0:
            count += 1
    chunk_stored[w, c] = 1 if count != 0 else 0
    if count != 0:
        wp.atomic_max(has_stored, w, 1)


class Shell:
    def __init__(self, model, count, dx, dt, device, soil=SAND):
        dense = min(dx / 2, _YIELD_DEPTH / 3)
        points, areas = _samples(model, dense)
        spans = np.zeros((len(points), 2, 3))
        steel = points
        if _PANEL:
            points, areas, spans = _panels(points, areas, _PANEL * max(dx, 2 * _YIELD_DEPTH))
            steel = np.unique(_samples(model, dx / 2)[0].round(6), axis=0)
            steel = steel[_halves(steel)]
        self.steel = wp.array(steel, dtype=wp.vec3, device=device)
        self.spans = wp.array(spans, dtype=_Span, device=device)
        self.points = wp.array(points, dtype=wp.vec3, device=device)
        self.areas = wp.array(areas, dtype=wp.vec3, device=device)
        self.partial = wp.empty((count, _CHUNK), dtype=wp.spatial_vector, device=device)
        self.stored = wp.zeros((count, len(points)), dtype=float, device=device)
        cuts = np.arange(0, len(points), _GROUP // _BOXES)
        room = np.linalg.norm(spans, axis=1)
        low = np.minimum.reduceat(points - room, cuts)
        high = np.maximum.reduceat(points + room, cuts)
        wide = np.arange(0, len(cuts), _BOXES)
        low[0], high[0] = np.minimum(low[0], 0.0), np.maximum(high[0], 0.0)
        pairs = (np.minimum.reduceat(low, wide), np.maximum.reduceat(high, wide)), (low, high)
        self.groups, self._boxes = (
            wp.array(np.stack((0.5 * (a + b), 0.5 * (b - a)), axis=1), dtype=_Box, device=device)
            for a, b in pairs
        )
        cuts = np.arange(0, len(steel), _GROUP)
        a, b = np.minimum.reduceat(steel, cuts), np.maximum.reduceat(steel, cuts)
        boxes = np.stack((0.5 * (a + b), 0.5 * (b - a)), axis=1)
        self.steel_groups = wp.array(boxes, dtype=_Box, device=device)
        self._lo, self._hi = wp.vec3(*low.min(axis=0)), wp.vec3(*high.max(axis=0))
        self.dt = dt
        self.change = None
        reach = np.linalg.norm(steel, axis=1).max() + _RUNOUT + 0.25 * _WIDTH + _YIELD_DEPTH
        side = 2 * int(np.ceil(reach / dx)) + 5
        shape = count, side, side
        self.bed = bed = _Bed()
        bed.dx, bed.dt = dx, dt
        bed.reach = float(np.linalg.norm(steel, axis=1).max())
        bed.points, bed.areas, bed.stored = self.points, self.areas, self.stored
        bed.spans = self.spans
        bed.stiffness = soil.stiffness
        bed.weight = soil.density * 9.81
        bed.friction = soil.steel_friction
        bed.adhesion = soil.adhesion
        bed.cohesion = soil.cohesion
        bed.elastic = soil.yield_pressure / soil.stiffness
        bed.flow = wp.zeros(shape, dtype=wp.vec2l, device=device)
        bed.depth = wp.zeros(shape, dtype=float, device=device)
        bed.relief = wp.zeros(shape, dtype=float, device=device)
        bed.out = wp.zeros(shape, dtype=int, device=device)
        bed.gain = wp.zeros(shape, dtype=int, device=device)
        bed.resistance = wp.empty_like(self.partial)
        bed.upper = wp.empty(count, dtype=float, device=device)
        bed.active = wp.zeros(count, dtype=int, device=device)
        bed.busy = wp.ones(count, dtype=int, device=device)
        bed.moved = wp.zeros(count, dtype=int, device=device)
        bed.has_stored = wp.zeros(count, dtype=int, device=device)
        bed.next_stored = wp.zeros(count, dtype=int, device=device)
        bed.cover = int(np.ceil(max(1.0, 2.0 * _YIELD_DEPTH / dx) / 2))
        bed.top = wp.zeros(shape, dtype=float, device=device)
        bed.wide = wp.zeros(shape, dtype=float, device=device)
        chunks = math.ceil(len(points) / _CHUNK)
        groups = math.ceil(len(points) / _GROUP)
        bed.chunk_stored = wp.zeros((count, groups), dtype=int, device=device)
        bed.rows = wp.empty((count, _GROUPS, chunks), dtype=wp.vec2i, device=device)
        bed.found, bed.packed = (
            wp.empty(bed.rows.shape, dtype=int, device=device) for _ in range(2)
        )
        bed.near = wp.empty(bed.rows.size, dtype=wp.vec3i, device=device)
        bed.listed, bed.kept, bed.base = (
            wp.zeros((count, _GROUPS), dtype=int, device=device) for _ in range(3)
        )
        bed.used = wp.zeros(3, dtype=int, device=device)
        self._motion = wp.empty(count, dtype=_Motion, device=device)
        cuda = wp.get_device(device).is_cuda
        slots = min(count * groups, max(_POOL, _ROWS * count)) * _GROUP if cuda else 0
        bed.hits = wp.empty(slots, dtype=wp.vec3i, device=device)
        bed.kind = wp.empty(slots, dtype=int, device=device)
        bed.force, bed.sweep, bed.scraped = (
            wp.empty(slots, dtype=wp.spatial_vector, device=device) for _ in range(3)
        )
        self._lanes = _CHUNK if cuda else 1
        self._passes = _NARROW if 2.0 * _YIELD_DEPTH <= dx else _WIDE

    def apply(self, height, compaction, pose, velocity, wrench):
        bed, motion, device = self.bed, self._motion, self.partial.device
        bed.height, bed.compaction = height, compaction
        count = self.partial.shape[0]
        self._launch(_look, count, bed, pose, velocity, motion, self._lo, self._hi)
        bed.used.zero_()
        self._launch(_near, (count, _GROUPS), bed, motion, self.groups, self._boxes)
        warps, lanes = (_SIFTS, _GROUP) if device.is_cuda else (1, 1)
        inputs = [bed, motion, warps]
        wp.launch_tiled(_sift, dim=warps, inputs=inputs, block_dim=lanes, device=device)
        self._launch(_rank, (count, _GROUPS), bed)
        if len(bed.hits):
            for kernel in self._passes:
                wp.launch(kernel, _TASKS, [bed, motion, _TASKS], device=device)
            self._launch(_add, (count, _GROUPS), bed, self.partial)
        wp.launch(_alone, self.partial.shape, [bed, motion, self.partial], device=device)
        self._launch(_yield, count, bed, pose, self.change, self.partial, wrench, velocity)

    def _launch(self, kernel, dim, *inputs):
        device = self.partial.device
        wp.launch_tiled(kernel, dim=dim, inputs=inputs, block_dim=self._lanes, device=device)

    def reset(self, mask=None):
        bed = self.bed
        if mask is None:
            self.stored.zero_()
            bed.has_stored.zero_()
            bed.chunk_stored.zero_()
        else:
            mask = np.asarray(mask)
            if mask.shape != (self.stored.shape[0],) or mask.dtype != np.bool_:
                raise ValueError("Expected one boolean per world")
            device = self.stored.device
            selected = wp.array(mask, dtype=wp.bool, device=device)
            bed.has_stored.zero_()
            args = [selected, self.stored, bed.has_stored, bed.chunk_stored]
            wp.launch(_reset, bed.chunk_stored.shape, args, device=device)
        scratch = [bed.flow, bed.depth, bed.relief, bed.out, bed.gain]
        for array in scratch:
            array.zero_()
