"""Integrate bearing and drag on bucket steel and move yielding soil ahead or sideways.
The tool pays for any increase in gravitational energy in addition to dissipative drag.
"""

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
_LAYER = 0.01
_UNITS = 2.0**23
_FLUX = 2.0**36
_EXACT = 2.0**24
_CENTRE = wp.vec3(*PAYLOAD_CENTRE)
_LANES = 256
_WARP = 32
_WARPS = _LANES // _WARP
STEEL_BLOCK = 16
_GROUP = 8
_NINE = 9
_Sum = wp.types.vector(length=12, dtype=wp.int64)
_Eight = wp.types.vector(length=_GROUP, dtype=float)
_Marks = wp.types.vector(length=_GROUP, dtype=int)
_Nine = wp.types.vector(length=_NINE, dtype=float)
_Cells = wp.types.vector(length=_NINE, dtype=int)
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
    probes: wp.array2d(dtype=wp.vec4)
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
    has_stored: wp.array(dtype=int)
    busy: wp.array(dtype=int)
    listed: wp.array2d(dtype=int)
    count: wp.array(dtype=int)
    yielding: wp.array2d(dtype=int)
    yields: wp.array(dtype=int)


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
class Steel:
    """Every sample of the bucket in blocks and groups of neighbours, with the boxes around them."""

    points: wp.array(dtype=wp.vec3)
    centre: wp.array(dtype=wp.vec3)
    half: wp.array(dtype=wp.vec3)
    group_centre: wp.array(dtype=wp.vec3)
    group_half: wp.array(dtype=wp.vec3)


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


def _steel(points, device):
    """Order the samples along a Z-shaped curve, so that a block of them lies close together."""
    place = np.floor((points - points.min(axis=0)) / 0.004).astype(np.int64)
    code = sum(((place >> bit) & 1) << (3 * bit + 2 - np.arange(3)) for bit in range(10))
    points = points[np.argsort(code.sum(axis=1), kind="stable")]
    points = np.pad(points, ((0, -len(points) % STEEL_BLOCK**2), (0, 0)), mode="edge")
    steel = Steel()
    steel.points = wp.array(points, dtype=wp.vec3, device=device)

    def boxes(size):
        block = points.reshape(-1, size, 3).astype(float)
        low, high = block.min(axis=1), block.max(axis=1)
        sides = 0.5 * (low + high), 0.5 * (high - low)
        return (wp.array(side, dtype=wp.vec3, device=device) for side in sides)

    steel.centre, steel.half = boxes(STEEL_BLOCK)
    steel.group_centre, steel.group_half = boxes(STEEL_BLOCK**2)
    return steel


def _panels(points, areas, size):
    """Merge samples into panels that keep their area, centre and spread about it."""
    normal = areas / np.linalg.norm(areas, axis=1)[:, None]
    tooth = points[:, 2] >= BUCKET_LENGTH - _TOOTH
    outer = (areas * (points - np.array(PAYLOAD_CENTRE))).sum(axis=1) > 0
    facing = np.rint(normal)
    cell = np.floor(points / size + 0.37)
    _, which = np.unique(np.c_[cell, facing, tooth, outer], axis=0, return_inverse=True)
    which, count = which.ravel(), which.max() + 1
    weight = np.linalg.norm(areas, axis=1)

    def total(values):
        return np.stack([np.bincount(which, v, count) for v in values.T], axis=1)

    whole = total(weight[:, None])
    centre = total(points * weight[:, None]) / whole
    facing = total(areas) / whole
    layer = np.rint(((points - centre[which]) * facing[which]).sum(axis=1) / _LAYER)
    _, which = np.unique(np.c_[which, layer], axis=0, return_inverse=True)
    which, count = which.ravel(), which.max() + 1
    whole = total(weight[:, None])
    centre = total(points * weight[:, None]) / whole
    apart = points - centre[which]
    square = (apart[:, :, None] * apart[:, None, :]).reshape(-1, 9)
    square = (total(square * weight[:, None]) / whole).reshape(-1, 3, 3)
    values, axes = np.linalg.eigh(square)
    spans = np.sqrt(3 * values[:, 1:].clip(0))[:, :, None] * axes[:, :, 1:].transpose(0, 2, 1)
    areas = total(areas)
    out = (areas * (centre - np.array(PAYLOAD_CENTRE))).sum(axis=1) > 0
    out &= centre[:, 2] < BUCKET_LENGTH - _TOOTH
    probes = _probes(points, which, centre, areas / whole)
    probes[:, :, 3] *= (out * np.linalg.norm(areas, axis=1))[:, None]
    return centre, areas, spans, probes


def _probes(points, which, centre, facing):
    """The corners, edge middles and centre of each panel, each once with its share of the nine."""
    along = np.eye(3)[(np.abs(facing).argmax(axis=1) + 1) % 3]
    along -= (along * facing).sum(axis=1)[:, None] * facing
    along /= np.linalg.norm(along, axis=1)[:, None]
    axes = np.stack([along, np.cross(facing, along)], axis=1)
    apart = (axes[which] * (points - centre[which])[:, None]).sum(axis=2)
    last = np.bincount(which).cumsum() - 1

    def most(score):
        return points[np.lexsort((score.round(9), which))[last]]

    corners = [most(apart @ way) for way in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    middles = [(a + b) / 2 for a, b in zip(corners, corners[1:] + corners[:1], strict=True)]
    middles = [most(-np.linalg.norm(points - middle[which], axis=1)) for middle in middles]
    probes = np.stack([*corners, *middles, centre], axis=1)
    same = (probes[:, :, None] == probes[:, None]).all(axis=3)
    share = np.where(same.argmax(axis=2) == np.arange(9), same.sum(axis=2) / 9, 0)
    order = np.argsort(-share, axis=1, kind="stable")[:, :, None]
    return np.take_along_axis(np.dstack([probes, share]), order, axis=1)


@wp.func_native("WP_TILE_SYNC();")
def _wait(): ...


@wp.func_native("tile.data(i) = value;")
def _put(tile: Any, i: int, value: Any):
    """Write to block memory without the barrier that comes with an assignment in Warp."""


@wp.func_native("wp::atomic_or(&words.data(i), bits);")
def _mark(words: Any, i: int, bits: wp.uint32): ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
for (int i = 16; i > 0; i /= 2) {
    const unsigned long long bits = (unsigned long long)value;
    const unsigned low = __shfl_xor_sync(0xffffffffu, (unsigned)bits, i);
    const unsigned high = __shfl_xor_sync(0xffffffffu, (unsigned)(bits >> 32), i);
    value += (wp::int64)(((unsigned long long)high << 32) | low);
}
#endif
return value;
""")
def _warp_sum(value: wp.int64) -> wp.int64:
    """The sum over the 32 lanes of a warp."""
    ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
atomicMax((int*)&wp::index(a, w, u, v), __float_as_int(value));
#else
wp::atomic_max(a, w, u, v, value);
#endif
""")
def _raise(a: wp.array3d(dtype=float), w: int, u: int, v: int, value: float):
    """Atomic maximum of floats that are never negative, which order as integers do."""


@wp.func
def _mean(depth: float, e: float):
    """Mean over a panel of the depth of its steel below a level, where only soil counts."""
    if depth >= e:
        return depth
    if depth <= -e:
        return 0.0
    return (depth + e) * (depth + e) / (4.0 * e)


@wp.func
def _wet(depth: float, e: float):
    """The share of a panel below a level."""
    if depth <= -e:
        return 0.0
    if depth >= e:
        return 1.0
    return (depth + e) / (2.0 * e)


@wp.func
def _patch(h: float, floor: float, e: float, stiffness: float, drag_limit: float):
    middle = h - floor
    depth = _mean(middle, e)
    return wp.vec3(
        depth,
        _wet(middle, e),
        stiffness * (depth - _mean(middle - drag_limit / stiffness, e)),
    )


@wp.func
def _half(up: wp.vec3, span: _Span):
    """Half the height of a panel."""
    return wp.length(span @ up)


@wp.func
def _cover(cell: int, centre: float, width: float):
    return wp.clamp(0.5 * (1.0 + width) - wp.abs(float(cell) - centre), 0.0, 1.0)


@wp.func
def _place(bed: _Bed, m: _Motion, r: wp.vec3, speed: wp.vec3):
    """The row, column and height a panel meets the soil at, at most one cell ahead of it."""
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
def _onto(bed: _Bed, at: wp.vec3):
    """The nearest place on the bed."""
    edge = float(bed.height.shape[1] - 1)
    return wp.vec3(wp.clamp(at[0], 0.0, edge), wp.clamp(at[1], 0.0, edge), at[2])


@wp.struct
class _Window:
    """Up to nine of the cells around a point, all read at the same time."""

    row: _Cells
    col: _Cells
    weight: _Nine
    height: _Nine


@wp.func
def _window(bed: _Bed, m: _Motion, w: int, at: wp.vec3, start: int):
    """The share of a point's square that is on each cell, none for a cell off the bed."""
    out = _Window()
    n, width, size = bed.height.shape[1], m.width, m.size
    left = int(wp.floor(at[0] - 0.5 * (width - 1.0)))
    back = int(wp.floor(at[1] - 0.5 * (width - 1.0)))
    a, b = start % size, start // size
    for q in range(_NINE):
        row, col = left + a, back + b
        weight = _cover(row, at[0], width) * _cover(col, at[1], width)
        inside = b < size and row >= 0 and row < n and col >= 0 and col < n
        out.weight[q] = wp.where(inside, weight, 0.0)
        out.height[q] = bed.height[w, wp.clamp(row, 0, n - 1), wp.clamp(col, 0, n - 1)]
        out.row[q] = row
        out.col[q] = col
        b = wp.where(a + 1 == size, b + 1, b)
        a = wp.where(a + 1 == size, 0, a + 1)
    return out


@wp.func
def _touching(bed: _Bed, m: _Motion, w: int, first: int, step: int):
    """Which of eight panels may be in soil or have energy to give back, read side by side."""
    n, last = bed.height.shape[1], bed.points.shape[0] - 1
    up = m.turn[2]
    energy, under, top = _Eight(), _Eight(), _Eight()
    left, back, marks = _Marks(), _Marks(), _Marks()
    for q in range(_GROUP):
        k = wp.min(first + q * step, last)
        point = bed.points[k]
        energy[q] = bed.stored[w, k]
        lowest = wp.transform_get_translation(m.bucket)[2] + wp.dot(up, point)
        lowest -= _half(up, bed.spans[k])
        r = m.turn @ point
        speed = wp.spatial_bottom(m.twist) + wp.cross(wp.spatial_top(m.twist), r)
        at = _place(bed, m, r, speed)
        under[q] = lowest
        left[q] = int(wp.floor(at[0] - 0.5 * (m.width - 1.0)))
        back[q] = int(wp.floor(at[1] - 0.5 * (m.width - 1.0)))
        top[q] = -_DEPTH
    if wp.min(under) < m.upper:
        for c in range(m.size * m.size):
            for q in range(_GROUP):
                row, col = left[q] + c % m.size, back[q] + c // m.size
                h = bed.height[w, wp.clamp(row, 0, n - 1), wp.clamp(col, 0, n - 1)]
                inside = row >= 0 and row < n and col >= 0 and col < n
                top[q] = wp.where(inside, wp.max(top[q], h), top[q])
    for q in range(_GROUP):
        near = energy[q] != 0.0 or (under[q] < m.upper and under[q] < top[q])
        marks[q] = wp.where(first + q * step <= last and near, 1, 0)
    return marks


@wp.func
def _heading(m: _Motion, point: wp.vec3, z: float, horizontal: wp.vec3):
    """The part of a point's motion that pushes soil ahead or aside."""
    drawing = wp.dot(horizontal, m.forward) * wp.dot(m.mouth, m.forward) > 0.0
    tooth = point[2] >= BUCKET_LENGTH - _TOOTH
    if tooth or (drawing and z >= m.lip[2] + point[1] * m.span[2]):
        return wp.dot(horizontal, m.across) * m.across
    return horizontal


@wp.func
def _bites(bed: _Bed, m: _Motion, w: int, k: int):
    """Whether soil anywhere near a panel stands high enough over its steel to yield."""
    low, high = wp.vec3(wp.inf, wp.inf, wp.inf), wp.vec2(-wp.inf, -wp.inf)
    for i in range(9):
        probe = bed.probes[k, i]
        r = m.turn @ wp.vec3(probe[0], probe[1], probe[2])
        at = _place(bed, m, r, wp.spatial_bottom(m.twist) + wp.cross(wp.spatial_top(m.twist), r))
        low = wp.min(low, at)
        high = wp.max(high, wp.vec2(at[0], at[1]))
    last = bed.height.shape[1] - 1
    reach = 0.5 * (m.width - 1.0)
    edge = float(last)
    left = int(wp.floor(wp.clamp(low[0], 0.0, edge) - reach))
    back = int(wp.floor(wp.clamp(low[1], 0.0, edge) - reach))
    right = int(wp.floor(wp.clamp(high[0], 0.0, edge) - reach)) + m.size
    front = int(wp.floor(wp.clamp(high[1], 0.0, edge) - reach)) + m.size
    left, back = wp.max(left, 0), wp.max(back, 0)
    rows, cols = wp.min(right, last + 1) - left, wp.min(front, last + 1) - back
    top = wp.float32(-_DEPTH)
    if rows > 0 and cols > 0:
        for start in range(0, rows * cols, _GROUP):
            for q in range(_GROUP):
                c = wp.min(start + q, rows * cols - 1)
                top = wp.max(top, bed.height[w, left + c // cols, back + c % cols])
    return top - wp.max(-_DEPTH, low[2]) > 0.999 * _YIELD_DEPTH


@wp.func
def _yield(bed: _Bed, m: _Motion, w: int, probe: wp.vec4):
    """Lower the soil a point of steel stands too deep in and return what it scrapes."""
    point = wp.vec3(probe[0], probe[1], probe[2])
    r = m.turn @ point
    speed = wp.spatial_bottom(m.twist) + wp.cross(wp.spatial_top(m.twist), r)
    at = _place(bed, m, r, speed)
    if _off(bed, at):
        return wp.spatial_vector()
    width, floor = m.width, wp.max(-_DEPTH, at[2])
    at = _onto(bed, at)
    low = bed.height[w, int(at[0] + 0.5), int(at[1] + 0.5)]
    ground = low
    under = wp.vec3()
    for start in range(0, m.size * m.size, _NINE):
        soil = _window(bed, m, w, at, start)
        for q in range(_NINE):
            if soil.weight[q] > 0.0:
                low = wp.min(low, soil.height[q])
                contact = soil.height[q] - floor
                if contact > 0.0:
                    deep = wp.max(0.0, contact - _YIELD_DEPTH)
                    under += soil.weight[q] * wp.vec3(contact, deep, 1.0)
    under = under / (width * width)
    if ground <= -_DEPTH or under[0] <= _YIELD_DEPTH:
        return wp.spatial_vector()
    behind = m.lip - wp.transform_get_translation(m.bucket) - r
    scrape = wp.vec3(speed[0], speed[1], 0.0)
    wall = wp.dot(behind, m.forward) * wp.sign(wp.dot(m.mouth, m.forward)) > _TOOTH
    if not wall or low > floor + _YIELD_DEPTH:
        scrape = _heading(m, point, at[2], scrape)
    pace = wp.length(scrape)
    if pace == 0.0:
        return wp.spatial_vector()
    rate = wp.min(4.0 * bed.dt * pace / (width * bed.dx), (under[0] - _YIELD_DEPTH) / under[1])
    for start in range(0, m.size * m.size, _NINE):
        soil = _window(bed, m, w, at, start)
        for q in range(_NINE):
            contact = soil.height[q] - floor
            if soil.weight[q] > 0.0 and contact > _YIELD_DEPTH:
                exposure = wp.min(1.0, soil.weight[q] * contact / _YIELD_DEPTH)
                amount = wp.min(1.0, rate * exposure) * (contact - _YIELD_DEPTH)
                if amount > 0.0:
                    u, v = soil.row[q] - m.start[0], soil.col[q] - m.start[1]
                    _raise(bed.relief, w, u, v, amount)
    face = (probe[3] * under[2] / wp.max(0.01, pace)) * scrape
    return wp.spatial_vector(wp.cross(r, face), face)


@wp.func
def _react(bed: _Bed, m: _Motion, w: int, k: int):
    """What a panel feels and does to the soil."""
    out = _Reaction()
    bucket, twist = m.bucket, m.twist
    width = m.width
    origin = wp.transform_get_translation(bucket)
    energy = bed.stored[w, k]
    point = bed.points[k]
    normal = bed.areas[k]
    span = bed.spans[k]
    if energy != 0.0:
        bed.stored[w, k] = 0.0
    e = _half(m.turn[2], span)
    if origin[2] + wp.dot(m.turn[2], point) - e >= m.upper:
        return out
    r = m.turn @ point
    speed = wp.spatial_bottom(twist) + wp.cross(wp.spatial_top(twist), r)
    at = _place(bed, m, r, speed)
    if _off(bed, at):
        return out
    floor = wp.max(-_DEPTH, at[2])
    horizontal = wp.vec3(speed[0], speed[1], 0.0)
    tooth = point[2] >= BUCKET_LENGTH - _TOOTH
    drawing = wp.dot(horizontal, m.forward) * wp.dot(m.mouth, m.forward) > 0.0
    push = _heading(m, point, at[2], horizontal)
    sliding = push if tooth and drawing else horizontal
    drag_limit = _DAMPING * wp.length(sliding)
    patch = wp.vec3()
    at = _onto(bed, at)
    ground = bed.height[w, int(at[0] + 0.5), int(at[1] + 0.5)]
    for start in range(0, m.size * m.size, _NINE):
        soil = _window(bed, m, w, at, start)
        for q in range(_NINE):
            if soil.weight[q] > 0.0:
                part = _patch(soil.height[q], floor, e, bed.stiffness, drag_limit)
                patch += soil.weight[q] * part
    patch = patch / (width * width)
    if ground <= -_DEPTH or patch[1] <= 0.0:
        return out
    depth = patch[0] / patch[1]
    steel = m.turn @ normal
    area = steel * patch[1]
    sweep = wp.dot(area, push)
    outer = wp.dot(normal, point - _CENTRE) > 0.0
    face = wp.vec3()
    if outer and sweep > 0.0:
        out.moved = 1
        travel = wp.normalize(push)
        volume = sweep * bed.dt / (width * width * patch[1])
        flux = travel * (volume / (bed.dx * bed.dx) * _FLUX)
        for start in range(0, m.size * m.size, _NINE):
            soil = _window(bed, m, w, at, start)
            for q in range(_NINE):
                middle = soil.height[q] - floor
                moved = flux * (soil.weight[q] * _wet(middle, e))
                cell = wp.vec2l(wp.int64(wp.round(moved[0])), wp.int64(wp.round(moved[1])))
                u, v = soil.row[q] - m.start[0], soil.col[q] - m.start[1]
                pushed = cell[0] != wp.int64(0) or cell[1] != wp.int64(0)
                if soil.weight[q] > 0.0 and pushed:
                    wp.atomic_add(bed.flow, w, u, v, cell)
                if soil.weight[q] > 0.0 and middle > -e:
                    _raise(bed.depth, w, u, v, middle + e)
        face += (sweep / wp.max(0.01, wp.length(push))) * travel
    if wp.abs(face[0]) + wp.abs(face[1]) > 0.0:
        out.moved = 1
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
    drag = patch[2] * wp.max(0.0, wp.dot(steel, direction))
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
    for k in range(lane, side * side, _LANES):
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
        bed.yields[w] = 0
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
    if not near and bed.has_stored[w] == 0:
        return
    m = _motion(bed, pose, velocity, w, peak)
    if not near:
        for k in range(lane, bed.points.shape[0], lanes):
            bed.stored[w, k] = 0.0
    else:
        for k in range(lane, bed.points.shape[0], lanes * _GROUP):
            marks = _touching(bed, m, w, k, lanes)
            found = wp.dot(marks, marks)
            if found > 0:
                item = wp.atomic_add(bed.count, w, found)
                for q in range(_GROUP):
                    if marks[q] != 0:
                        bed.listed[w, item] = k + q * lanes
                        item += 1
    _wait()
    felt = _Sum()
    for item in range(lane, bed.count[w], lanes):
        k = bed.listed[w, item]
        first = bed.probes[k, 0]
        if first[3] > 0.0 and _bites(bed, m, w, k):
            bed.yielding[w, wp.atomic_add(bed.yields, w, 1)] = k
        out = _react(bed, m, w, k)
        for axis in range(6):
            felt[axis] += wp.int64(wp.round(out.force[axis] * _EXACT))
            felt[6 + axis] += wp.int64(wp.round(out.sweep[axis] * _EXACT))
        if out.moved != 0:
            _mark(words, 0, wp.uint32(1))
        if out.stored != 0:
            _mark(words, 1, wp.uint32(1))
    _wait()
    for item in range(lane, 9 * bed.yields[w], lanes):
        probe = bed.probes[bed.yielding[w, item // 9], item % 9]
        if probe[3] > 0.0:
            face = _yield(bed, m, w, probe)
            if wp.abs(face[3]) + wp.abs(face[4]) > 0.0:
                _mark(words, 0, wp.uint32(1))
                for axis in range(6):
                    felt[6 + axis] += wp.int64(wp.round(face[axis] * _EXACT))
    for axis in range(12):
        value = _warp_sum(felt[axis])
        if lane % _WARP == 0:
            _put(exact, axis * _WARPS + lane // _WARP, value)
    _wait()
    moved = words[0] != wp.uint32(0)
    if lane == 0:
        bed.has_stored[w] = int(words[1])
        _put(sums, 12, 0.0)
    if moved:
        for k in range(lane, side * side, lanes):
            _push(bed, pose, w, k // side, k % side)
        _wait()
        for k in range(lane, _LANES, lanes):
            _put(parts, k, _commit(bed, pose, bed_change, w, k))
    _wait()
    for part in range(lane, 12 if moved else 6, lanes):
        value = wp.int64(0)
        for k in range((lanes + _WARP - 1) // _WARP):
            value += exact[part, k]
        _put(sums, part, float(value) / _EXACT)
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
        dense = _samples(model, min(dx / 2, _YIELD_DEPTH / 3))
        points, areas, spans, probes = _panels(*dense, dx / 2)
        steel = np.unique(dense[0].astype(np.float32), axis=0)
        self.steel = _steel(steel, device)
        self.probes = wp.array(probes, dtype=wp.vec4, device=device)
        self.spans = wp.array(spans, dtype=_Span, device=device)
        self.points = wp.array(points, dtype=wp.vec3, device=device)
        self.areas = wp.array(areas, dtype=wp.vec3, device=device)
        self.stored = wp.zeros((count, len(points)), dtype=float, device=device)
        self._lo, self._hi = wp.vec3(*steel.min(axis=0)), wp.vec3(*steel.max(axis=0))
        self.dt = dt
        self.change = None
        reach = np.linalg.norm(steel, axis=1).max() + _RUNOUT + 0.25 * _WIDTH + _YIELD_DEPTH
        side = 2 * int(np.ceil(reach / dx)) + 5
        shape = count, side, side
        self.bed = bed = _Bed()
        bed.dx, bed.dt = dx, dt
        bed.points, bed.areas, bed.stored = self.points, self.areas, self.stored
        bed.spans, bed.probes = self.spans, self.probes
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
        bed.busy = wp.ones(count, dtype=int, device=device)
        bed.has_stored = wp.zeros(count, dtype=int, device=device)
        bed.count = wp.zeros(count, dtype=int, device=device)
        bed.listed = wp.empty(self.stored.shape, dtype=int, device=device)
        bed.yields = wp.zeros(count, dtype=int, device=device)
        bed.yielding = wp.empty(self.stored.shape, dtype=int, device=device)
        self._lanes = _LANES if wp.get_device(device).is_cuda else 1

    def apply(self, height, compaction, pose, velocity, wrench):
        bed, device = self.bed, self.stored.device
        bed.height, bed.compaction = height, compaction
        inputs = [bed, pose, velocity, self._lo, self._hi, self.change, wrench]
        shape = {"dim": len(self.stored), "block_dim": self._lanes, "device": device}
        wp.launch_tiled(_press, inputs=inputs, **shape)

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
        for array in (bed.flow, bed.depth, bed.relief, bed.out, bed.gain):
            array.zero_()
