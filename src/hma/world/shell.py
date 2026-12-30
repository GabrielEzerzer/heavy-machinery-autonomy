"""Integrate bearing and drag on bucket steel and move yielding soil ahead or sideways.
The tool pays for any increase in gravitational energy in addition to dissipative drag.
"""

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
_FLUX = 2.0**26
_FINE = 2.0**24
_CENTRE = wp.vec3(*PAYLOAD_CENTRE)
_LOWEST = float(os.environ.get("LOWEST", 1))
_PANEL = float(os.environ.get("PANEL", 0.5))
_FACES = float(os.environ.get("FACES", 1))
_LANES = 256
_CACHED = 52
WARP = 32
_WARPS = _LANES // WARP
_GROUP = 32
_CLUSTER = 8
_Box = wp.types.matrix(shape=(2, 3), dtype=wp.float32)
_Sum = wp.types.vector(length=12, dtype=wp.int64)
_Span = wp.types.matrix(shape=(2, 3), dtype=wp.float32)


@wp.struct
class _Bed:
    dx: float
    dt: float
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
    flow: wp.array3d(dtype=wp.vec2i)
    depth: wp.array3d(dtype=float)
    relief: wp.array3d(dtype=float)
    out: wp.array3d(dtype=int)
    gain: wp.array3d(dtype=int)
    has_stored: wp.array(dtype=int)
    busy: wp.array(dtype=int)
    listed: wp.array2d(dtype=int)
    count: wp.array(dtype=int)


@wp.struct
class _Motion:
    bucket: wp.transform
    turn: wp.mat33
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
    sweep: wp.spatial_vector
    moved: int
    stored: int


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
        if len(part) <= _CLUSTER:
            result.append(part)
            continue
        axis = np.ptp(points[part], axis=0).argmax()
        part = part[points[part, axis].argsort(kind="stable")]
        block = _CLUSTER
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


@wp.func_native("""
#if defined(__CUDA_ARCH__)
atomicMax((int*)&tile.data(i), __float_as_int(value));
#else
wp::atomic_max((float*)&tile.data(i), value);
#endif
""")
def _lift(tile: Any, i: int, value: float):
    """The same in block memory."""


@wp.func_native("""
#if defined(__CUDA_ARCH__)
return __int_as_float(value);
#else
return reinterpret_cast<const float&>(value);
#endif
""")
def _float(value: int) -> float: ...


@wp.func
def _read(tile: Any, i: int):
    return _float(tile[i])


@wp.func_native("wp::atomic_add(&tile.data(i), value);")
def _pile(tile: Any, i: int, value: int): ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
for (int i = 16; i > 0; i /= 2) {
    const unsigned long long v = (unsigned long long)value;
    const unsigned lo = __shfl_xor_sync(0xffffffffu, (unsigned)v, i);
    const unsigned hi = __shfl_xor_sync(0xffffffffu, (unsigned)(v >> 32), i);
    value += (wp::int64)(((unsigned long long)hi << 32) | lo);
}
#endif
return value;
""")
def _warp_sum(value: wp.int64) -> wp.int64: ...


@wp.func
def _lowest(height: float, up: wp.vec3, box: _Box):
    """The lowest point of a box on the bucket, or a little under it."""
    return height + wp.dot(up, box[0]) - wp.dot(wp.abs(up), box[1]) - 1.0e-5


@wp.func
def _mean(depth: float, e: float):
    """Mean over a panel of the depth of its steel below a level, where only soil counts."""
    if depth >= e:
        return depth
    under = wp.max(0.0, depth + e)
    return under * under / (4.0 * e)


@wp.func
def _wet(depth: float, e: float):
    """The share of a panel below a level."""
    return wp.clamp((depth + e) / (2.0 * e), 0.0, 1.0)


@wp.func
def _patch(h: float, floor: float, e: float, stiffness: float, drag_limit: float):
    middle = h - floor
    depth = _mean(middle, e)
    return wp.vec4(
        depth,
        _wet(middle, e),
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
    motion = motion * (bed.dx / wp.max(bed.dx, wp.length(motion)))
    p = wp.transform_get_translation(m.bucket) + r + motion
    return wp.vec3(p[0] / bed.dx + half, p[1] / bed.dx + half, p[2])


@wp.func
def _off(bed: _Bed, at: wp.vec3):
    edge = float(bed.height.shape[1]) - 0.5
    return at[0] < -0.5 or at[0] >= edge or at[1] < -0.5 or at[1] >= edge


@wp.func
def _touches(bed: _Bed, m: _Motion, held: wp.bool, w: int, k: int):
    """Whether a panel may be in soil or has energy to give back."""
    if held:
        if bed.stored[w, k] != 0.0:
            return True
    up = m.turn[2]
    under = wp.transform_get_translation(m.bucket)[2] + wp.dot(up, bed.points[k])
    under -= _half(up, bed.spans[k])
    if under >= m.upper:
        return False
    r = m.turn @ bed.points[k]
    at = _place(bed, m, r, wp.spatial_bottom(m.twist) + wp.cross(wp.spatial_top(m.twist), r))
    n = bed.height.shape[1]
    left = int(wp.floor(at[0] - 0.5 * (m.width - 1.0)))
    back = int(wp.floor(at[1] - 0.5 * (m.width - 1.0)))
    top = wp.float32(-_DEPTH)
    for c in range(m.size * m.size):
        row, col = left + c % m.size, back + c // m.size
        if row >= 0 and row < n and col >= 0 and col < n:
            top = wp.max(top, bed.height[w, row, col])
    return under < top


@wp.func
def _shove(
    bed: _Bed,
    pile: Any,
    side: int,
    w: int,
    u: int,
    v: int,
    weight: float,
    middle: float,
    e: float,
    p: _Shove,
):
    """Move soil in one cell of a panel's patch, whose surface is so far above its centre."""
    contact = middle + _LOWEST * e
    c = u * side + v
    if p.relief and contact > _YIELD_DEPTH:
        exposure = wp.min(1.0, weight * contact / _YIELD_DEPTH)
        fraction = wp.min(1.0, p.rate * exposure)
        amount = fraction * (contact - _YIELD_DEPTH)
        if side > 0:
            _lift(pile, 3 * side * side + c, amount)
        else:
            _raise(bed.relief, w, u, v, amount)
    if p.sweeps:
        moved = p.flux * (weight * _wet(middle, e))
        row, col = int(wp.round(moved[0])), int(wp.round(moved[1]))
        if side > 0:
            _pile(pile, 2 * c, row)
            _pile(pile, 2 * c + 1, col)
            _lift(pile, 2 * side * side + c, contact)
        else:
            wp.atomic_add(bed.flow, w, u, v, wp.vec2i(row, col))
            _raise(bed.depth, w, u, v, contact)


@wp.func
def _react(bed: _Bed, m: _Motion, pile: Any, side: int, held: wp.bool, w: int, k: int):
    """What a panel feels and does to the soil."""
    out = _Reaction()
    bucket, twist, start = m.bucket, m.twist, m.start
    width, size = m.width, m.size
    origin = wp.transform_get_translation(bucket)
    n = bed.height.shape[1]
    energy = wp.float32(0.0)
    if held:
        energy = bed.stored[w, k]
        if energy != 0.0:
            bed.stored[w, k] = 0.0
    e = _half(m.turn[2], bed.spans[k])
    if origin[2] + wp.dot(m.turn[2], bed.points[k]) - e >= m.upper:
        return out
    r = m.turn @ bed.points[k]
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
    low = bed.height[w, int(x + 0.5), int(y + 0.5)]
    if low <= -_DEPTH:
        return out
    for c in range(size * size):
        row, col = left + c % size, back + c // size
        weight = _cover(row, x, width) * _cover(col, y, width)
        if weight > 0.0 and row >= 0 and row < n and col >= 0 and col < n:
            z = bed.height[w, row, col]
            low = wp.min(low, z)
            patch += weight * _patch(z, floor, e, bed.stiffness, drag_limit)
    patch = patch / (width * width)
    if patch[1] <= 0.0:
        return out
    depth = patch[0] / patch[1]
    steel = m.turn @ bed.areas[k]
    area = steel * patch[1]
    sweep = wp.dot(area, push)
    outer = wp.dot(bed.areas[k], bed.points[k] - _CENTRE) > 0.0
    behind = wp.dot(m.lip - (origin + r), m.forward) * wp.sign(wp.dot(m.mouth, m.forward))
    wall = behind > _TOOTH and low <= floor + _YIELD_DEPTH
    scrape = horizontal if wall else push
    relief = not tooth and patch[0] > _YIELD_DEPTH and wp.length(scrape) > 0.0
    if outer and (relief or sweep > 0.0):
        out.moved = 1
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
        for c in range(size * size):
            row, col = left + c % size, back + c // size
            weight = _cover(row, x, width) * _cover(col, y, width)
            if weight > 0.0 and row >= 0 and row < n and col >= 0 and col < n:
                middle = bed.height[w, row, col] - floor
                if middle > -e:
                    _shove(
                        bed, pile, side, w, row - start[0], col - start[1], weight, middle, e, shove
                    )
        face = wp.vec3()
        if relief:
            face += (wp.length(area) / wp.max(0.01, wp.length(scrape))) * scrape
        if sweep > 0.0:
            face += (sweep / wp.max(0.01, wp.length(push))) * travel
        out.sweep = wp.spatial_vector(wp.cross(r, face), face)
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
    upper: float,
):
    m = _Motion()
    m.bucket = pose[w, 1]
    m.twist = velocity[w, 1]
    m.turn = wp.quat_to_matrix(wp.transform_get_rotation(m.bucket))
    m.upper = upper
    m.mouth = wp.transform_vector(m.bucket, wp.vec3(1.0, 0.0, 0.0))
    m.span = wp.transform_vector(m.bucket, wp.vec3(0.0, 1.0, 0.0))
    m.forward = wp.normalize(wp.vec3(m.span[1], -m.span[0], 0.0))
    m.across = wp.vec3(-m.forward[1], m.forward[0], 0.0)
    m.lip = wp.transform_point(m.bucket, wp.vec3(0.0, 0.0, BUCKET_LENGTH))
    m.start = _start(m.bucket, bed.dx, bed.height.shape[1], bed.flow.shape[1])
    m.width = wp.max(1.0, 2.0 * _YIELD_DEPTH / bed.dx)
    m.size = int(wp.ceil(m.width)) + 1
    return m


@wp.func
def _push(
    bed: _Bed,
    pose: wp.array2d(dtype=wp.transform),
    pile: Any,
    side: int,
    w: int,
    u: int,
    v: int,
):
    flow, deep, relief = wp.vec2i(), wp.float32(0.0), wp.float32(0.0)
    if side > 0:
        k = u * side + v
        flow = wp.vec2i(pile[2 * k], pile[2 * k + 1])
        deep, relief = _read(pile, 2 * side * side + k), _read(pile, 3 * side * side + k)
    else:
        flow = wp.vec2i(bed.flow[w, u, v])
        deep, relief = wp.float32(bed.depth[w, u, v]), wp.float32(bed.relief[w, u, v])
    move = wp.vec2(float(flow[0]), float(flow[1])) / _FLUX
    bed.out[w, u, v] = 0
    if wp.length_sq(move) == 0.0 and relief == 0.0:
        return
    n = bed.height.shape[1]
    start = _start(pose[w, 1], bed.dx, n, bed.flow.shape[1])
    i, j = start[0] + u, start[1] + v
    h, c = bed.height[w, i, j], bed.compaction[w, i, j]
    depth = wp.min(_MOBILIZED * wp.length(move), deep)
    offset = wp.normalize(move) * (_RUNOUT / bed.dx)
    if relief > depth:
        depth = relief
        bucket = pose[w, 1]
        centre = wp.transform_get_translation(bucket)
        span = wp.transform_vector(bucket, wp.vec3(0.0, 1.0, 0.0))
        beside = wp.normalize(wp.vec2(span[0], span[1]))
        mid = 0.5 * float(n - 1)
        r = wp.vec2((float(i) - mid) * bed.dx - centre[0], (float(j) - mid) * bed.dx - centre[1])
        lateral = wp.dot(beside, r)
        runout = _RUNOUT + 0.5 * wp.max(0.0, 0.5 * _WIDTH - wp.abs(lateral))
        offset = beside * (runout / bed.dx if lateral >= 0.0 else -runout / bed.dx)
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
    cached: wp.bool,
    w: int,
    lane: int,
):
    pushed = wp.float64(0.0)
    side = bed.flow.shape[1]
    start = _start(pose[w, 1], bed.dx, bed.height.shape[1], side)
    rise = wp.float32(0.0)
    for k in range(lane, side * side, _LANES):
        u, v = k // side, k % side
        gain = wp.int32(bed.gain[w, u, v])
        loss = wp.int32(bed.out[w, u, v])
        if not cached:
            bed.flow[w, u, v] = wp.vec2i()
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


def _pass(cached):
    """The kernel that gathers pushed soil in block memory, if a window this wide fits there."""
    cells = max(1, 4 * cached * cached)

    @wp.kernel
    def _press(
        bed: _Bed,
        pose: wp.array2d(dtype=wp.transform),
        velocity: wp.array2d(dtype=wp.spatial_vector),
        lo: wp.vec3,
        hi: wp.vec3,
        bed_change: wp.array(dtype=wp.float64),
        wrench: wp.array2d(dtype=wp.spatial_vector),
    ):
        """Add up what every panel feels, lane after lane, and move the soil it pushes."""
        w, lane = wp.tid()
        if bed.busy[w] == 0:
            if lane == 0:
                bed.has_stored[w] = 0
            return
        held = bed.has_stored[w] != 0
        pile = wp.tile_empty(shape=cells, dtype=int, storage="shared")
        lanes, side, n = wp.block_dim(), bed.flow.shape[1], bed.height.shape[1]
        parts = wp.tile_empty(shape=_LANES, dtype=float, storage="shared")
        sums = wp.tile_empty(shape=13, dtype=float, storage="shared")
        exact = wp.tile_empty(shape=(12, _WARPS), dtype=wp.int64, storage="shared")
        words = wp.tile_empty(shape=2, dtype=wp.uint32, storage="shared")
        start = _start(pose[w, 1], bed.dx, n, side)
        peak = wp.float32(-_DEPTH)
        for k in range(lane, side * side, lanes):
            i, j = start[0] + k // side, start[1] + k % side
            if i >= 0 and i < n and j >= 0 and j < n:
                peak = wp.max(peak, bed.height[w, i, j])
        _put(parts, lane, peak)
        if lane == 0:
            bed.count[w] = 0
        for k in range(lane, 2, lanes):
            _put(words, k, wp.uint32(0))
        _wait()
        if lane < 16:
            for k in range(lane, lanes, 16):
                peak = wp.max(peak, parts[k])
        _wait()
        if lane < 16:
            _put(parts, lane, peak)
        _wait()
        for k in range(wp.min(16, lanes)):
            peak = wp.max(peak, parts[k])
        _wait()
        near = _box_min_z(pose[w, 1], lo, hi) - 1.0e-5 < peak
        if not near and not held:
            return
        m = _motion(bed, pose, velocity, w, peak)
        for k in range(lane, cells, lanes):
            _put(pile, k, 0)
        for k in range(lane, bed.points.shape[0], lanes):
            if not near:
                bed.stored[w, k] = 0.0
            elif _touches(bed, m, held, w, k):
                bed.listed[w, wp.atomic_add(bed.count, w, 1)] = k
        _wait()
        felt = _Sum()
        for item in range(lane, bed.count[w], lanes):
            out = _react(bed, m, pile, cached, held, w, bed.listed[w, item])
            for axis in range(6):
                felt[axis] += wp.int64(wp.round(out.force[axis] * _FINE))
                felt[6 + axis] += wp.int64(wp.round(out.sweep[axis] * _FINE))
            if out.moved != 0:
                _mark(words, 0, wp.uint32(1))
            if out.stored != 0:
                _mark(words, 1, wp.uint32(1))
        for axis in range(12):
            value = _warp_sum(felt[axis])
            if lane % WARP == 0:
                _put(exact, axis * _WARPS + lane // WARP, value)
        _wait()
        moved = words[0] != wp.uint32(0)
        if lane == 0:
            bed.has_stored[w] = int(words[1])
            _put(sums, 12, 0.0)
        if moved:
            for k in range(lane, side * side, lanes):
                _push(bed, pose, pile, cached, w, k // side, k % side)
            _wait()
            for k in range(lane, _LANES, lanes):
                _put(parts, k, _commit(bed, pose, bed_change, cached > 0, w, k))
        _wait()
        for part in range(lane, 12 if moved else 6, lanes):
            value = wp.int64(0)
            for k in range((lanes + WARP - 1) // WARP):
                value += exact[part, k]
            _put(sums, part, float(value) / _FINE)
        if moved and lane == lanes - 1:
            rise = wp.float32(0.0)
            for k in range(_LANES):
                rise += parts[k]
            _put(sums, 12, rise)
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

    return _press


@wp.kernel
def _reset(
    mask: wp.array(dtype=wp.bool),
    stored: wp.array2d(dtype=float),
    has_stored: wp.array(dtype=int),
):
    w, k = wp.tid()
    if mask[w]:
        stored[w, k] = 0.0
        has_stored[w] = 0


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
        self.stored = wp.zeros((count, len(points)), dtype=float, device=device)
        cuts = np.arange(0, len(steel), _GROUP)
        a, b = np.minimum.reduceat(steel, cuts), np.maximum.reduceat(steel, cuts)
        boxes = np.stack((0.5 * (a + b), 0.5 * (b - a)), axis=1)
        self.steel_groups = wp.array(boxes, dtype=_Box, device=device)
        self._lo, self._hi = wp.vec3(*a.min(axis=0)), wp.vec3(*b.max(axis=0))
        self.dt = dt
        self.change = None
        reach = np.linalg.norm(steel, axis=1).max() + _RUNOUT + 0.25 * _WIDTH + _YIELD_DEPTH
        side = 2 * int(np.ceil(reach / dx)) + 5
        shape = count, side, side
        self.bed = bed = _Bed()
        bed.dx, bed.dt = dx, dt
        bed.points, bed.areas, bed.stored = self.points, self.areas, self.stored
        bed.spans = self.spans
        bed.stiffness = soil.stiffness
        bed.weight = soil.density * 9.81
        bed.friction = soil.steel_friction
        bed.adhesion = soil.adhesion
        bed.cohesion = soil.cohesion
        bed.elastic = soil.yield_pressure / soil.stiffness
        bed.flow = wp.zeros(shape, dtype=wp.vec2i, device=device)
        bed.depth = wp.zeros(shape, dtype=float, device=device)
        bed.relief = wp.zeros(shape, dtype=float, device=device)
        bed.out = wp.zeros(shape, dtype=int, device=device)
        bed.gain = wp.zeros(shape, dtype=int, device=device)
        bed.busy = wp.ones(count, dtype=int, device=device)
        bed.has_stored = wp.zeros(count, dtype=int, device=device)
        bed.count = wp.zeros(count, dtype=int, device=device)
        bed.listed = wp.empty(self.stored.shape, dtype=int, device=device)
        cuda = wp.get_device(device).is_cuda
        self._press = _pass(side if cuda and side <= _CACHED else 0)
        self._lanes = _LANES if cuda else 1

    def apply(self, height, compaction, pose, velocity, wrench):
        bed, device = self.bed, self.stored.device
        bed.height, bed.compaction = height, compaction
        inputs = [bed, pose, velocity, self._lo, self._hi, self.change, wrench]
        shape = {"dim": len(self.stored), "block_dim": self._lanes, "device": device}
        wp.launch_tiled(self._press, inputs=inputs, **shape)

    def reset(self, mask=None):
        bed = self.bed
        if mask is None:
            self.stored.zero_()
            bed.has_stored.zero_()
        else:
            mask = np.asarray(mask)
            if mask.shape != (self.stored.shape[0],) or mask.dtype != np.bool_:
                raise ValueError("Expected one boolean per world")
            device = self.stored.device
            selected = wp.array(mask, dtype=wp.bool, device=device)
            args = [selected, self.stored, bed.has_stored]
            wp.launch(_reset, self.stored.shape, args, device=device)
        scratch = [bed.flow, bed.depth, bed.relief, bed.out, bed.gain]
        for array in scratch:
            array.zero_()
