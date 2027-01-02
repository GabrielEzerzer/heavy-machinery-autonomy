"""Integrate bearing and drag on bucket steel and move yielding soil ahead or sideways.
The tool pays for any increase in gravitational energy in addition to dissipative drag.
"""

import math

import numpy as np
import warp as wp

from hma.machine.kinematics import BUCKET_LENGTH
from hma.world import balance
from hma.world.balance import PAYLOAD_CENTRE
from hma.world.column import SAMPLES as _SAMPLES
from hma.world.column import SIDE as _SIDE
from hma.world.column import ground
from hma.world.column import parts as _parts
from hma.world.column import surface as _surface
from hma.world.cutting import _TIP, _TOOTH, _WIDTH
from hma.world.footprint import _DAMPING, _DEPTH
from hma.world.lanes import put, wait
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
_FINDERS = 32768
_WARPS = 1024
STEEL_BLOCK = STEEL_GROUP = 16
_BLOCK = 16
_CLEAR = 1.0e-4
_SEARCHERS = 32
_ROOT2 = math.sqrt(2.0)
_Sum = wp.types.vector(length=12, dtype=wp.int64)
_Span = wp.types.matrix(shape=(2, 3), dtype=wp.float32)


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
class _Bed:
    dx: float
    cell: float
    inverse: float
    parts: int
    dt: float
    height: wp.array3d(dtype=float)
    compaction: wp.array3d(dtype=float)
    subcells: wp.array4d(dtype=float)
    uneven: wp.array(dtype=float)
    points: wp.array(dtype=wp.vec3)
    areas: wp.array(dtype=wp.vec3)
    spans: wp.array(dtype=_Span)
    probes: wp.array2d(dtype=wp.vec4)
    distinct: wp.array(dtype=int)
    centre: wp.array(dtype=wp.vec3)
    half: wp.array(dtype=wp.vec4)
    stored: wp.array2d(dtype=float)
    stiffness: float
    weight: float
    friction: float
    adhesion: float
    cohesion: float
    elastic: float
    rise: float
    slide: float
    slides: int
    low: wp.vec3
    high: wp.vec3
    zone: wp.array(dtype=wp.vec4i)
    flow: wp.array3d(dtype=wp.vec2l)
    depth: wp.array3d(dtype=float)
    relief: wp.array3d(dtype=float)
    steel: wp.array3d(dtype=float)
    tops: wp.array3d(dtype=float)
    soil: wp.array3d(dtype=float)
    out: wp.array3d(dtype=int)
    gain: wp.array3d(dtype=int)
    has_stored: wp.array(dtype=int)
    busy: wp.array(dtype=int)
    motion: wp.array(dtype=_Motion)
    near: wp.array(dtype=int)
    moved: wp.array(dtype=int)
    felt: wp.array2d(dtype=wp.int64)
    charged: wp.array2d(dtype=int)
    blocks: wp.array(dtype=wp.vec2i)
    listed: wp.array2d(dtype=int)
    count: wp.array(dtype=int)
    yielding: wp.array2d(dtype=int)
    yields: wp.array(dtype=int)
    sites: wp.array(dtype=int)
    hands: wp.array(dtype=wp.vec2i)
    probed: wp.array(dtype=wp.vec3i)
    dealt: wp.array(dtype=int)


@wp.struct
class _Reaction:
    force: wp.spatial_vector
    sweep: wp.spatial_vector
    moved: int
    stored: int


@wp.struct
class Steel:
    """Every sample of the bucket in blocks of neighbours, each with the box around it."""

    points: wp.array(dtype=wp.vec3)
    centre: wp.array(dtype=wp.vec3)
    half: wp.array(dtype=wp.vec3)
    group_centre: wp.array(dtype=wp.vec3)
    group_half: wp.array(dtype=wp.vec3)
    groups: wp.array3d(dtype=int)
    group_count: wp.array2d(dtype=int)
    blocks: wp.array3d(dtype=int)
    block_count: wp.array2d(dtype=int)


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


def _curve(points):
    """The order of points along a Z-shaped curve."""
    place = np.floor((points - points.min(axis=0)) / 0.004).astype(np.int64)
    code = sum(((place >> bit) & 1) << (3 * bit + 2 - np.arange(3)) for bit in range(10))
    return np.argsort(code.sum(axis=1), kind="stable")


def _steel(points, count, device):
    """Order the samples so that a block of them lies close together."""
    points = points[_curve(points)]
    points = np.pad(points, ((0, -len(points) % STEEL_BLOCK), (0, 0)), mode="edge")
    block = points.reshape(-1, STEEL_BLOCK, 3).astype(float)
    low, high = block.min(axis=1), block.max(axis=1)
    steel = Steel()
    steel.points = wp.array(points, dtype=wp.vec3, device=device)
    steel.centre = wp.array(0.5 * (low + high), dtype=wp.vec3, device=device)
    steel.half = wp.array(0.5 * (high - low), dtype=wp.vec3, device=device)
    first = np.arange(0, len(low), STEEL_GROUP)
    parts = max(1, _SEARCHERS // count) if wp.get_device(device).is_cuda else 1
    share = -(-len(first) // parts)
    steel.blocks = wp.empty((count, parts, share * STEEL_GROUP), dtype=int, device=device)
    steel.groups = wp.empty((count, parts, share), dtype=int, device=device)
    low, high = np.minimum.reduceat(low, first), np.maximum.reduceat(high, first)
    steel.group_centre = wp.array(0.5 * (low + high), dtype=wp.vec3, device=device)
    steel.group_half = wp.array(0.5 * (high - low), dtype=wp.vec3, device=device)
    steel.block_count = wp.zeros((count, parts), dtype=int, device=device)
    steel.group_count = wp.zeros((count, parts), dtype=int, device=device)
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
    probes, distinct = _probes(points, which, centre, areas / whole)
    probes[:, :, 3] *= (out * np.linalg.norm(areas, axis=1))[:, None]
    return centre, areas, spans, probes, distinct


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
    return np.take_along_axis(np.dstack([probes, share]), order, axis=1), (share > 0).sum(axis=1)


@wp.func_native("WP_TILE_SYNC();")
def _wait(): ...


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


@wp.func_native("""
#if defined(__CUDA_ARCH__)
float* low = &wp::index(a, w, u, v);
const int bits = __float_as_int(value);
if (bits < 0)
    atomicMax((unsigned*)low, (unsigned)bits);
else
    atomicMin((int*)low, bits);
#else
wp::atomic_min(a, w, u, v, value);
#endif
""")
def _lower(a: wp.array3d(dtype=float), w: int, u: int, v: int, value: float):
    """Atomic minimum of floats in one step, as those below zero order backwards as integers."""


@wp.func_native("""
#if defined(__CUDA_ARCH__)
const float near = __fmul_rn(length, inverse);
return __fmaf_rn(__fmaf_rn(-cell, near, length), inverse, near);
#else
return length / cell;
#endif
""")
def _across(length: float, cell: float, inverse: float) -> float:
    """A length in contact cells, rounded as a division is, from the rounded inverse of a cell."""
    ...


@wp.func
def _ground(bed: _Bed, w: int, row: int, col: int):
    """The soil in one contact cell, which is a part of a wide column the lip has shaped."""
    return ground(bed.height, bed.subcells, bed.parts, w, row, col)


@wp.func
def _cells(bed: _Bed):
    """Contact cells along a side of the bed."""
    return bed.height.shape[1] * bed.parts


@wp.func
def _level(bed: _Bed, m: _Motion, w: int, row: int, col: int):
    """The soil in one contact cell before the bucket moves it, as noted for those under it."""
    u, v = row - m.start[0], col - m.start[1]
    if u < 0 or v < 0 or u >= bed.soil.shape[1] or v >= bed.soil.shape[2]:
        return _ground(bed, w, row, col)
    return bed.soil[w, u, v]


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
def _patch(middle: float, e: float, stiffness: float, sunk: float):
    depth = _mean(middle, e)
    return wp.vec3(
        depth,
        _wet(middle, e),
        stiffness * (depth - _mean(middle - sunk, e)),
    )


@wp.func
def _half(up: wp.vec3, span: _Span):
    """Half the height of a panel."""
    return wp.length(span @ up)


@wp.func
def _cover(cell: int, centre: float, width: float):
    return wp.clamp(0.5 * (1.0 + width) - wp.abs(float(cell) - centre), 0.0, 1.0)


@wp.func
def _place(bed: _Bed, m: _Motion, r: wp.vec3):
    """The row, column and height a panel meets the soil at, where the lip has already cut."""
    half = 0.5 * float(_cells(bed) - 1)
    p = wp.transform_get_translation(m.bucket) + r
    x, y = _across(p[0], bed.cell, bed.inverse), _across(p[1], bed.cell, bed.inverse)
    return wp.vec3(x + half, y + half, p[2])


@wp.func
def _off(bed: _Bed, at: wp.vec3):
    edge = float(_cells(bed)) - 0.5
    return at[0] < -0.5 or at[0] >= edge or at[1] < -0.5 or at[1] >= edge


@wp.func
def _top(bed: _Bed, m: _Motion, w: int, low: wp.vec2i, high: wp.vec2i):
    """The highest soil in the groups of contact cells that hold these first and last ones."""
    last = _cells(bed) - 1
    first = wp.vec2i(wp.max(m.start[0], 0) // _SIDE, wp.max(m.start[1], 0) // _SIDE)
    top = wp.float32(-_DEPTH)
    for i in range(wp.max(low[0], 0) // _SIDE, wp.min(high[0], last) // _SIDE + 1):
        for j in range(wp.max(low[1], 0) // _SIDE, wp.min(high[1], last) // _SIDE + 1):
            u, v = i - first[0], j - first[1]
            if u < 0 or v < 0 or u >= bed.tops.shape[1] or v >= bed.tops.shape[2]:
                return wp.inf
            top = wp.max(top, bed.tops[w, u, v])
    return top


@wp.func
def _near(bed: _Bed, m: _Motion, w: int, b: int):
    """Whether any panel of a block may be in soil."""
    half = bed.half[b]
    size = wp.vec3(half[0], half[1], half[2])
    centre = m.turn @ bed.centre[b]
    low = wp.transform_get_translation(m.bucket)[2] + centre[2]
    low -= wp.dot(wp.abs(m.turn[2]), size) + half[3] + _CLEAR
    if low >= m.upper:
        return False
    at = _place(bed, m, centre)
    reach = 0.5 * (m.width - 1.0)
    x = (wp.dot(wp.abs(m.turn[0]), size) + _CLEAR) / bed.cell
    y = (wp.dot(wp.abs(m.turn[1]), size) + _CLEAR) / bed.cell
    first = wp.vec2i(int(wp.floor(at[0] - x - reach)), int(wp.floor(at[1] - y - reach)))
    last = wp.vec2i(int(wp.floor(at[0] + x - reach)), int(wp.floor(at[1] + y - reach)))
    return low < _top(bed, m, w, first, last + wp.vec2i(m.size - 1, m.size - 1))


@wp.func
def _touches(bed: _Bed, m: _Motion, w: int, k: int):
    """Whether a panel may be in soil or has energy to give back."""
    if bed.stored[w, k] != 0.0:
        return True
    up = m.turn[2]
    under = wp.transform_get_translation(m.bucket)[2] + wp.dot(up, bed.points[k])
    under -= _half(up, bed.spans[k])
    if under >= m.upper:
        return False
    r = m.turn @ bed.points[k]
    at = _place(bed, m, r)
    n = _cells(bed)
    left = int(wp.floor(at[0] - 0.5 * (m.width - 1.0)))
    back = int(wp.floor(at[1] - 0.5 * (m.width - 1.0)))
    if under < -_DEPTH:
        return True
    far = wp.vec2i(left + m.size - 1, back + m.size - 1)
    if under >= _top(bed, m, w, wp.vec2i(left, back), far):
        return False
    for col in range(wp.max(back, 0), wp.min(back + m.size, n)):
        for row in range(wp.max(left, 0), wp.min(left + m.size, n)):
            if under < _level(bed, m, w, row, col):
                return True
    return False


@wp.func
def _heading(m: _Motion, point: wp.vec3, z: float, horizontal: wp.vec3):
    """The part of a point's motion that pushes soil ahead or aside."""
    drawing = wp.dot(horizontal, m.forward) * wp.dot(m.mouth, m.forward) > 0.0
    tooth = point[2] >= BUCKET_LENGTH - _TOOTH
    if tooth or (drawing and z >= m.lip[2] + point[1] * m.span[2]):
        return wp.dot(horizontal, m.across) * m.across
    return horizontal


@wp.func
def _yield(bed: _Bed, m: _Motion, w: int, probe: wp.vec4):
    """Apply the distributed scrape and the local one at the interpolated steel contact.

    A narrow ridge can penetrate the steel without lifting the mean over the pressure patch.
    Use the larger displacement at each cell so the two contributions never move it twice.
    """
    point = wp.vec3(probe[0], probe[1], probe[2])
    r = m.turn @ point
    speed = wp.spatial_bottom(m.twist) + wp.cross(wp.spatial_top(m.twist), r)
    at = _place(bed, m, r)
    if _off(bed, at):
        return wp.spatial_vector()
    n, width, size = _cells(bed), m.width, m.size
    x = wp.clamp(at[0], 0.0, float(n - 1))
    y = wp.clamp(at[1], 0.0, float(n - 1))
    floor = wp.max(-_DEPTH, at[2])
    left = int(wp.floor(x - 0.5 * (width - 1.0)))
    back = int(wp.floor(y - 0.5 * (width - 1.0)))
    low = _level(bed, m, w, int(x + 0.5), int(y + 0.5))
    if low <= -_DEPTH:
        return wp.spatial_vector()
    under = wp.vec3()
    local = wp.vec2()
    for col in range(wp.max(back, 0), wp.min(back + size, n)):
        beside = _cover(col, y, width)
        for row in range(wp.max(left, 0), wp.min(left + size, n)):
            weight = _cover(row, x, width) * beside
            if weight > 0.0:
                ground = _level(bed, m, w, row, col)
                low = wp.min(low, ground)
                contact = ground - floor
                share = _cover(row, x, 1.0) * _cover(col, y, 1.0)
                if contact > 0.0:
                    local += share * wp.vec2(contact, wp.max(0.0, contact - _YIELD_DEPTH))
                    under += weight * wp.vec3(contact, wp.max(0.0, contact - _YIELD_DEPTH), 1.0)
    under = under / (width * width)
    if under[1] <= 0.0 or wp.max(under[0], local[0]) <= _YIELD_DEPTH:
        return wp.spatial_vector()
    behind = m.lip - wp.transform_get_translation(m.bucket) - r
    scrape = wp.vec3(speed[0], speed[1], 0.0)
    wall = wp.dot(behind, m.forward) * wp.sign(wp.dot(m.mouth, m.forward)) > _TOOTH
    if not wall or low > floor + _YIELD_DEPTH:
        scrape = _heading(m, point, at[2], scrape)
    pace = wp.length(scrape)
    if pace == 0.0:
        return wp.spatial_vector()
    travel = 4.0 * bed.dt * pace
    rate = wp.min(travel / (width * bed.cell), wp.max(0.0, under[0] - _YIELD_DEPTH) / under[1])
    direct = wp.float32(0.0)
    if local[0] > _YIELD_DEPTH and local[1] > 0.0:
        direct = wp.min(travel / _YIELD_DEPTH, (local[0] - _YIELD_DEPTH) / local[1])
    for col in range(wp.max(back, 0), wp.min(back + size, n)):
        beside = _cover(col, y, width)
        for row in range(wp.max(left, 0), wp.min(left + size, n)):
            weight = _cover(row, x, width) * beside
            contact = _level(bed, m, w, row, col) - floor
            u, v = row - m.start[0], col - m.start[1]
            if weight > 0.0 and contact > _YIELD_DEPTH:
                exposure = wp.min(1.0, weight * contact / _YIELD_DEPTH)
                share = _cover(row, x, 1.0) * _cover(col, y, 1.0)
                hit = wp.min(1.0, share * contact / _YIELD_DEPTH)
                fraction = wp.min(1.0, wp.max(rate * exposure, direct * hit))
                amount = fraction * (contact - _YIELD_DEPTH)
                if amount > bed.relief[w, u, v]:
                    _raise(bed.relief, w, u, v, amount)
    face = (probe[3] * under[2] / wp.max(0.01, pace)) * scrape
    return wp.spatial_vector(wp.cross(r, face), face)


@wp.func
def _hold(bed: _Bed, start: wp.vec2i, w: int, p: wp.vec3):
    """Note how low steel stands in a contact cell, where it holds back a slide."""
    half = 0.5 * float(_cells(bed))
    u = int(wp.floor(_across(p[0], bed.cell, bed.inverse) + half)) - start[0]
    v = int(wp.floor(_across(p[1], bed.cell, bed.inverse) + half)) - start[1]
    if u >= 0 and v >= 0 and u < bed.steel.shape[1] and v < bed.steel.shape[2]:
        if p[2] < bed.steel[w, u, v]:
            _lower(bed.steel, w, u, v, p[2])


@wp.func
def _bites(bed: _Bed, m: _Motion, w: int, k: int):
    """Hold back slides with a panel and see if soil near it stands high enough to yield."""
    origin = wp.transform_get_translation(m.bucket)
    lowest = origin[2] + wp.dot(m.turn[2], bed.points[k]) - _half(m.turn[2], bed.spans[k])
    holds = bed.parts > 1 and not lowest >= m.upper
    outer = bed.probes[k, 0][3] > 0.0
    if not holds and not outer:
        return False
    low, high = wp.vec3(wp.inf, wp.inf, wp.inf), wp.vec2(-wp.inf, -wp.inf)
    for i in range(bed.distinct[k]):
        probe = bed.probes[k, i]
        r = m.turn @ wp.vec3(probe[0], probe[1], probe[2])
        if holds:
            _hold(bed, m.start, w, origin + r)
        at = _place(bed, m, r)
        low = wp.min(low, at)
        high = wp.max(high, wp.vec2(at[0], at[1]))
    if not outer:
        return False
    last = _cells(bed) - 1
    reach = 0.5 * (m.width - 1.0)
    edge = float(last)
    left = int(wp.floor(wp.clamp(low[0], 0.0, edge) - reach))
    back = int(wp.floor(wp.clamp(low[1], 0.0, edge) - reach))
    right = int(wp.floor(wp.clamp(high[0], 0.0, edge) - reach)) + m.size
    front = int(wp.floor(wp.clamp(high[1], 0.0, edge) - reach)) + m.size
    floor = wp.max(-_DEPTH, low[2])
    top = _top(bed, m, w, wp.vec2i(left, back), wp.vec2i(right - 1, front - 1))
    if top - floor <= 0.999 * _YIELD_DEPTH:
        return False
    for row in range(wp.max(left, 0), wp.min(right, last + 1)):
        for col in range(wp.max(back, 0), wp.min(front, last + 1)):
            if _level(bed, m, w, row, col) - floor > 0.999 * _YIELD_DEPTH:
                return True
    return False


@wp.func
def _react(bed: _Bed, m: _Motion, w: int, k: int):
    """What a panel feels and does to the soil."""
    out = _Reaction()
    bucket, twist = m.bucket, m.twist
    width, size = m.width, m.size
    origin = wp.transform_get_translation(bucket)
    n = _cells(bed)
    energy = bed.stored[w, k]
    if energy != 0.0:
        bed.stored[w, k] = 0.0
    e = _half(m.turn[2], bed.spans[k])
    if origin[2] + wp.dot(m.turn[2], bed.points[k]) - e >= m.upper:
        return out
    r = m.turn @ bed.points[k]
    speed = wp.spatial_bottom(twist) + wp.cross(wp.spatial_top(twist), r)
    at = _place(bed, m, r)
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
    push = _heading(m, bed.points[k], at[2], horizontal)
    sliding = push if tooth and drawing else horizontal
    drag_limit = _DAMPING * wp.length(sliding)
    patch = wp.vec3()
    if _level(bed, m, w, int(x + 0.5), int(y + 0.5)) <= -_DEPTH:
        return out
    first = wp.vec2i(wp.max(left, 0), wp.max(back, 0))
    last = wp.vec2i(wp.min(left + size, n), wp.min(back + size, n))
    sunk = drag_limit / bed.stiffness
    for col in range(first[1], last[1]):
        beside = _cover(col, y, width)
        for row in range(first[0], last[0]):
            weight = _cover(row, x, width) * beside
            if weight > 0.0:
                middle = _level(bed, m, w, row, col) - floor
                patch += weight * _patch(middle, e, bed.stiffness, sunk)
    patch = patch / (width * width)
    if patch[1] <= 0.0:
        return out
    depth = patch[0] / patch[1]
    steel = m.turn @ bed.areas[k]
    area = steel * patch[1]
    sweep = wp.dot(area, push)
    outer = wp.dot(bed.areas[k], bed.points[k] - _CENTRE) > 0.0
    face = wp.vec3()
    if outer and sweep > 0.0:
        out.moved = 1
        travel = wp.normalize(push)
        volume = sweep * bed.dt / (width * width * patch[1])
        flux = travel * (volume / (bed.cell * bed.cell) * _FLUX)
        for col in range(first[1], last[1]):
            beside = _cover(col, y, width)
            for row in range(first[0], last[0]):
                weight = _cover(row, x, width) * beside
                if weight == 0.0:
                    continue
                middle = _level(bed, m, w, row, col) - floor
                moved = flux * (weight * _wet(middle, e))
                cell = wp.vec2l(wp.int64(wp.round(moved[0])), wp.int64(wp.round(moved[1])))
                u, v = row - m.start[0], col - m.start[1]
                if cell[0] != wp.int64(0) or cell[1] != wp.int64(0):
                    wp.atomic_add(bed.flow, w, u, v, cell)
                if middle > -e and middle + e > bed.depth[w, u, v]:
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
        bed.charged[w, k // _BLOCK] = 1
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
def _window(bed: _Bed, bucket: wp.transform):
    """The first contact cell of the soil a bucket can move."""
    start = _start(bucket, bed.dx, bed.height.shape[1], bed.flow.shape[1] // bed.parts)
    return wp.vec2i(start[0] * bed.parts, start[1] * bed.parts)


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
    m.start = _window(bed, m.bucket)
    m.width = wp.max(1.0, 2.0 * _YIELD_DEPTH / bed.cell)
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
    n = _cells(bed)
    start = _window(bed, pose[w, 1])
    i, j = start[0] + u, start[1] + v
    h, c = _ground(bed, w, i, j), bed.compaction[w, i // bed.parts, j // bed.parts]
    depth = wp.min(_MOBILIZED * wp.length(move), bed.depth[w, u, v])
    offset = wp.normalize(move) * (_RUNOUT / bed.cell)
    if relief > depth:
        depth = relief
        bucket = pose[w, 1]
        centre = wp.transform_get_translation(bucket)
        span = wp.transform_vector(bucket, wp.vec3(0.0, 1.0, 0.0))
        side = wp.normalize(wp.vec2(span[0], span[1]))
        mid = 0.5 * float(n - 1)
        r = wp.vec2(
            (float(i) - mid) * bed.cell - centre[0], (float(j) - mid) * bed.cell - centre[1]
        )
        lateral = wp.dot(side, r)
        runout = _RUNOUT + 0.5 * wp.max(0.0, 0.5 * _WIDTH - wp.abs(lateral))
        offset = side * (runout / bed.cell if lateral >= 0.0 else -runout / bed.cell)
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
    start: wp.vec2i,
    box: wp.vec4i,
    touched: wp.vec4i,
    bed_change: wp.array(dtype=wp.float64),
    w: int,
    lane: int,
    lanes: int,
):
    """Move the exchanged soil in the touched columns and return the work it takes to raise it.

    A column has one compaction, so its contact cells add only their own squared heights.
    """
    pushed = wp.float64(0.0)
    parts = bed.parts
    share = 1.0 / float(parts * parts)
    rise = wp.float32(0.0)
    rows, side = box[2] - box[0], box[3] - box[1]
    for k in range(lane, rows * side, lanes):
        i, j = box[0] + k // side, box[1] + k % side
        if i < touched[0] or j < touched[1] or i >= touched[2] or j >= touched[3]:
            continue
        gain, loss = wp.int32(0), wp.int32(0)
        for part in range(parts * parts):
            u = (box[0] + k // side) * parts - start[0] + part // parts
            v = (box[1] + k % side) * parts - start[1] + part % parts
            gain += bed.gain[w, u, v]
            loss += bed.out[w, u, v]
            bed.flow[w, u, v] = wp.vec2l(wp.int64(0), wp.int64(0))
            bed.depth[w, u, v] = 0.0
            bed.relief[w, u, v] = 0.0
        if gain == 0 and loss == 0:
            continue
        h = bed.height[w, i, j]
        c = bed.compaction[w, i, j]
        released = 0.0
        if loss > 0:
            released = wp.min(c, wp.round(share * float(loss) * c / (_DEPTH + h + c)) / _UNITS)
        dm = share * float(gain - loss) / _UNITS
        dh = dm + released
        rise += 0.5 * (dm * (2.0 * h + dm) + released * (_DEPTH + h + dm) + dh * c)
        if parts > 1:
            rise -= 0.5 * dh * dh
        bed.height[w, i, j] = wp.max(-_DEPTH, h + dh)
        bed.compaction[w, i, j] = c - released
        pushed += wp.float64(bed.height[w, i, j]) - wp.float64(h)
        pushed += wp.float64(bed.compaction[w, i, j]) - wp.float64(c)
        peak = wp.float32(-_DEPTH)
        for part in range(parts * parts):
            u = (box[0] + k // side) * parts - start[0] + part // parts
            v = (box[1] + k % side) * parts - start[1] + part % parts
            if parts > 1:
                local = _surface(bed.subcells[w, i, j, part], bed.subcells[w, i, j, _SAMPLES], h)
                change = float(bed.gain[w, u, v] - bed.out[w, u, v]) / _UNITS
                if loss > 0:
                    change += released * (float(bed.out[w, u, v]) / (share * float(loss)))
                rise += 0.5 * share * change * (2.0 * (local - h) + change)
                local = wp.max(-_DEPTH, local + change)
                bed.subcells[w, i, j, part] = local
                peak = wp.max(peak, local)
            bed.gain[w, u, v] = 0
            bed.out[w, u, v] = 0
        if parts > 1:
            bed.subcells[w, i, j, _SAMPLES] = bed.height[w, i, j]
            if peak - bed.height[w, i, j] > bed.uneven[w]:
                wp.atomic_max(bed.uneven, w, peak - bed.height[w, i, j])
    if bed_change and pushed != wp.float64(0.0):
        wp.atomic_add(bed_change, w, pushed)
    return bed.weight * bed.dx * bed.dx * rise


@wp.func
def _around(bed: _Bed, bucket: wp.transform):
    """The box on the ground that the bucket stands over."""
    low, high = wp.vec2(wp.inf, wp.inf), wp.vec2(-wp.inf, -wp.inf)
    for k in range(8):
        corner = wp.vec3(
            bed.low[0] if (k & 1) == 0 else bed.high[0],
            bed.low[1] if (k & 2) == 0 else bed.high[1],
            bed.low[2] if (k & 4) == 0 else bed.high[2],
        )
        p = wp.transform_point(bucket, corner)
        low = wp.min(low, wp.vec2(p[0], p[1]))
        high = wp.max(high, wp.vec2(p[0], p[1]))
    return wp.vec4(low[0], low[1], high[0], high[1])


@wp.func
def _nearby(bed: _Bed, bucket: wp.transform):
    """First and last columns around the bucket in which slides follow the contact cells."""
    box = _around(bed, bucket)
    n = bed.height.shape[1]
    half = 0.5 * float(n)
    return wp.vec4i(
        wp.max(0, int(wp.floor(box[0] / bed.dx + half)) - 1),
        wp.max(0, int(wp.floor(box[1] / bed.dx + half)) - 1),
        wp.min(n, int(wp.floor(box[2] / bed.dx + half)) + 2),
        wp.min(n, int(wp.floor(box[3] / bed.dx + half)) + 2),
    )


@wp.func
def _under(bed: _Bed, m: _Motion):
    """First and last groups of contact cells that panels of the bucket can stand over."""
    box, n = _around(bed, m.bucket), _cells(bed)
    half, margin = 0.5 * float(n), m.size + 1
    out = wp.vec4i()
    for axis in range(2):
        start = wp.max(m.start[axis], 0) // _SIDE
        low = int(wp.floor(box[axis] / bed.cell + half)) - margin
        high = int(wp.floor(box[axis + 2] / bed.cell + half)) + margin
        out[axis] = wp.max(wp.clamp(low, 0, n - 1) // _SIDE, start)
        end = start + bed.tops.shape[1] - 1
        out[axis + 2] = wp.min(wp.clamp(high, 0, n - 1) // _SIDE, end)
    return out


@wp.func
def _bladed(bed: _Bed, bucket: wp.transform, w: int):
    """Whether the blade reaches below the highest soil nearby. Not all of it is panels."""
    low = wp.float32(wp.inf)
    for k in range(4):
        y = _WIDTH * (float(k % 2) - 0.5)
        point = _TIP + float(k // 2) * wp.vec3(-0.134, 0.0, -0.124) + wp.vec3(0.0, y, 0.0)
        low = wp.min(low, wp.transform_point(bucket, point)[2])
    return low < bed.motion[w].upper


@wp.func
def _peaks(bed: _Bed, m: _Motion, w: int, lane: int, lanes: int):
    """Note the soil in the contact cells under the bucket and the highest of every group."""
    box, n = _under(bed, m), _cells(bed)
    rows, cols = wp.max(0, box[2] - box[0] + 1), wp.max(0, box[3] - box[1] + 1)
    for k in range(lane, rows * cols, lanes):
        i, j = box[0] + k // cols, box[1] + k % cols
        top = wp.float32(-_DEPTH)
        for part in range(_SIDE * _SIDE):
            row, col = i * _SIDE + part // _SIDE, j * _SIDE + part % _SIDE
            if row < n and col < n:
                level = _ground(bed, w, row, col)
                top = wp.max(top, level)
                u, v = row - m.start[0], col - m.start[1]
                if u >= 0 and v >= 0 and u < bed.soil.shape[1] and v < bed.soil.shape[2]:
                    bed.soil[w, u, v] = level
        u = i - wp.max(m.start[0], 0) // _SIDE
        bed.tops[w, u, j - wp.max(m.start[1], 0) // _SIDE] = top


@wp.func
def _slide(bed: _Bed, zone: wp.vec4i, start: wp.vec2i, w: int, row: int, col: int):
    """Exchange soil above repose with the contact cells around one unless steel stands between."""
    u, v = row - start[0], col - start[1]
    h, steel = bed.soil[w, u, v], bed.steel[w, u, v]
    incoming, outgoing = wp.int32(0), wp.int32(0)
    for k in range(9):
        x, y = row + k // 3 - 1, col + k % 3 - 1
        i, j = x // _SIDE, y // _SIDE
        inside = x >= 0 and y >= 0 and i >= zone[0] and j >= zone[1]
        if k == 4 or not inside or i >= zone[2] or j >= zone[3]:
            continue
        diagonal = x != row and y != col
        other = bed.soil[w, x - start[0], y - start[1]]
        drop = wp.abs(other - h)
        excess = drop - bed.rise * wp.where(diagonal, _ROOT2, 1.0)
        if excess <= 0.0:
            continue
        if wp.min(steel, bed.steel[w, x - start[0], y - start[1]]) <= wp.max(h, other):
            continue
        if other < h:
            receiver = bed.compaction[w, i, j]
        else:
            receiver = bed.compaction[w, row // _SIDE, col // _SIDE]
        excess = wp.min(excess, wp.max(0.0, drop - 0.5 * receiver))
        amount = int(wp.round(excess * bed.slide * wp.where(diagonal, 0.5, 1.0)))
        if other < h:
            outgoing += amount
        else:
            incoming += amount
    bed.gain[w, u, v] = incoming
    bed.out[w, u, v] = outgoing


@wp.func
def _turns(block: int, blocks: int, dealt: int):
    """The first and last of the hands a warp plays, next to each other so that few change site."""
    share = (dealt + blocks - 1) // blocks
    return wp.vec2i(wp.min(block * share, dealt), wp.min((block + 1) * share, dealt))


@wp.func
def _gather(bed: _Bed, w: int, lane: int, felt: _Sum):
    """Add what the lanes of a warp felt to their site. Whole numbers add up in any order."""
    for axis in range(12):
        value = _warp_sum(felt[axis])
        if lane == 0 and value != wp.int64(0):
            wp.atomic_add(bed.felt, w, axis, value)


@wp.kernel
def _approach(
    bed: _Bed,
    pose: wp.array2d(dtype=wp.transform),
    velocity: wp.array2d(dtype=wp.spatial_vector),
    lo: wp.vec3,
    hi: wp.vec3,
):
    """List the sites whose steel may be in soil and how their buckets move."""
    w, lane = wp.tid()
    if lane == 0:
        bed.near[w] = 0
    if bed.busy[w] == 0:
        if lane == 0:
            bed.has_stored[w] = 0
        return
    lanes, side = wp.block_dim(), bed.flow.shape[1] // bed.parts
    n = bed.height.shape[1]
    parts = wp.tile_empty(shape=_LANES, dtype=float, storage="shared")
    start = _start(pose[w, 1], bed.dx, n, side)
    peak = wp.float32(-_DEPTH)
    for k in range(lane, side * side, lanes):
        i, j = start[0] + k // side, start[1] + k % side
        if i >= 0 and i < n and j >= 0 and j < n:
            peak = wp.max(peak, bed.height[w, i, j])
    put(parts, lane, peak)
    _wait()
    if lane < 16:
        for k in range(lane, lanes, 16):
            peak = wp.max(peak, parts[k])
    _wait()
    if lane < 16:
        put(parts, lane, peak)
    _wait()
    for k in range(wp.min(16, lanes)):
        peak = wp.max(peak, parts[k])
    if bed.parts > 1:
        peak += bed.uneven[w]
    if _box_min_z(pose[w, 1], lo, hi) - 1.0e-5 < peak:
        for axis in range(lane, 12, lanes):
            bed.felt[w, axis] = wp.int64(0)
        if lane == 0:
            bed.near[w] = 1
            bed.moved[w] = 0
            bed.has_stored[w] = 0
            bed.count[w] = 0
            bed.yields[w] = 0
            bed.motion[w] = _motion(bed, pose, velocity, w, peak)
            bed.sites[wp.atomic_add(bed.dealt, 0, 1)] = w
        _peaks(bed, _motion(bed, pose, velocity, w, peak), w, lane, lanes)
    elif bed.has_stored[w] != 0:
        for k in range(lane, bed.points.shape[0], lanes):
            bed.stored[w, k] = 0.0
        _wait()
        if lane == 0:
            bed.has_stored[w] = 0


@wp.kernel
def _sift(bed: _Bed, lanes: int):
    """List the blocks of every site with panels that may be in soil or have energy."""
    blocks = bed.centre.shape[0]
    for item in range(wp.tid(), bed.dealt[0] * blocks, lanes):
        w, b = bed.sites[item // blocks], item % blocks
        charged = bed.charged[w, b] != 0
        if charged:
            bed.charged[w, b] = 0
        if charged or _near(bed, bed.motion[w], w, b):
            bed.blocks[wp.atomic_add(bed.dealt, 3, 1)] = wp.vec2i(w, b)


@wp.kernel
def _find(bed: _Bed, lanes: int):
    """List the panels of these blocks that may be in soil or have energy to give back."""
    for item in range(wp.tid(), bed.dealt[3] * _BLOCK, lanes):
        block = bed.blocks[item // _BLOCK]
        w, k = block[0], block[1] * _BLOCK + item % _BLOCK
        if k < bed.points.shape[0] and _touches(bed, bed.motion[w], w, k):
            bed.listed[w, wp.atomic_add(bed.count, w, 1)] = k


@wp.kernel
def _deal(bed: _Bed):
    """Deal each site's panels in hands that a warp plays at once."""
    w = wp.tid()
    if bed.near[w] != 0:
        hands = (bed.count[w] + _WARP - 1) // _WARP
        first = wp.atomic_add(bed.dealt, 1, hands)
        for k in range(hands):
            bed.hands[first + k] = wp.vec2i(w, k * _WARP)


@wp.kernel
def _feel(bed: _Bed, blocks: int):
    """Deal the points of the panels that make soil yield, then add up what every panel feels."""
    block, lane = wp.tid()
    lanes = wp.block_dim()
    biting = wp.tile_empty(shape=_WARP, dtype=int, storage="shared")
    place = wp.tile_empty(shape=2, dtype=int, storage="shared")
    for hand in range(block, bed.dealt[1], blocks):
        w, start = bed.hands[hand][0], bed.hands[hand][1]
        m = bed.motion[w]
        count = wp.min(_WARP, bed.count[w] - start)
        for k in range(lane, _WARP, lanes):
            bites = wp.int32(-1)
            if k < count and _bites(bed, m, w, bed.listed[w, start + k]):
                bites = bed.listed[w, start + k]
            put(biting, k, bites)
        _wait()
        found = wp.int32(0)
        for k in range(_WARP):
            if biting[k] >= 0:
                found += 1
        if found > 0:
            hands = (9 * found + _WARP - 1) // _WARP
            if lane == 0:
                put(place, 0, wp.atomic_add(bed.yields, w, found))
                put(place, 1, wp.atomic_add(bed.dealt, 2, hands))
            _wait()
            first = place[0]
            for k in range(lane, hands, lanes):
                probed = wp.vec3i(w, 9 * first + k * _WARP, 9 * (first + found))
                bed.probed[place[1] + k] = probed
            at = wp.int32(first)
            for k in range(_WARP):
                if biting[k] >= 0:
                    if k % lanes == lane:
                        bed.yielding[w, at] = biting[k]
                    at += 1
        _wait()
    turns = _turns(block, blocks, bed.dealt[1])
    site = wp.int32(-1)
    felt = _Sum()
    for hand in range(turns[0], turns[1]):
        w, start = bed.hands[hand][0], bed.hands[hand][1]
        m = bed.motion[w]
        if w != site:
            if site >= 0:
                _gather(bed, site, lane, felt)
            felt = _Sum()
            site = w
        for k in range(start + lane, wp.min(start + _WARP, bed.count[w]), lanes):
            out = _react(bed, m, w, bed.listed[w, k])
            for axis in range(6):
                felt[axis] += wp.int64(wp.round(out.force[axis] * _EXACT))
                felt[6 + axis] += wp.int64(wp.round(out.sweep[axis] * _EXACT))
            if out.moved != 0:
                bed.moved[w] = 1
            if out.stored != 0:
                bed.has_stored[w] = 1
        wait()
    if site >= 0:
        _gather(bed, site, lane, felt)


@wp.kernel
def _dent(bed: _Bed, blocks: int):
    """Let soil yield under the dealt points."""
    block, lane = wp.tid()
    lanes = wp.block_dim()
    for hand in range(block, bed.dealt[2], blocks):
        dealt = bed.probed[hand]
        w = dealt[0]
        m = bed.motion[w]
        felt = _Sum()
        for item in range(dealt[1] + lane, wp.min(dealt[1] + _WARP, dealt[2]), lanes):
            probe = bed.probes[bed.yielding[w, item // 9], item % 9]
            if probe[3] > 0.0:
                face = _yield(bed, m, w, probe)
                if wp.abs(face[3]) + wp.abs(face[4]) > 0.0:
                    bed.moved[w] = 1
                    for axis in range(6):
                        felt[6 + axis] += wp.int64(wp.round(face[axis] * _EXACT))
        _gather(bed, w, lane, felt)


@wp.kernel
def _shift(
    bed: _Bed,
    pose: wp.array2d(dtype=wp.transform),
    velocity: wp.array2d(dtype=wp.spatial_vector),
    bed_change: wp.array(dtype=wp.float64),
    wrench: wp.array2d(dtype=wp.spatial_vector),
):
    """Move the soil the panels push and give the bucket what they feel."""
    w, lane = wp.tid()
    lanes, side = wp.block_dim(), bed.flow.shape[1]
    parts = wp.tile_empty(shape=_LANES, dtype=float, storage="shared")
    if w == 0:
        for k in range(lane, bed.dealt.shape[0], lanes):
            bed.dealt[k] = 0
    if lane == 0 and bed.parts > 1:
        bed.zone[w] = wp.vec4i()
    if bed.near[w] == 0:
        return
    start = _window(bed, pose[w, 1])
    moved = bed.moved[w] != 0
    if moved:
        i, j, wide = start[0] // bed.parts, start[1] // bed.parts, side // bed.parts
        whole = wp.vec4i(i, j, i + wide, j + wide)
        box = _under(bed, bed.motion[w])
        row, col = wp.max(box[0] * _SIDE, start[0]), wp.max(box[1] * _SIDE, start[1])
        rows = wp.min(box[2] * _SIDE + _SIDE, start[0] + side) - row
        cols = wp.min(box[3] * _SIDE + _SIDE, start[1] + side) - col
        rows, cols = wp.max(0, rows), wp.max(0, cols)
        for k in range(lane, rows * cols, lanes):
            _push(bed, pose, w, row + k // cols - start[0], col + k % cols - start[1])
        _wait()
        reach = int(wp.ceil((_RUNOUT + 0.25 * _WIDTH) / bed.cell)) + 1
        touched = wp.vec4i(
            wp.max(0, row - reach) // bed.parts,
            wp.max(0, col - reach) // bed.parts,
            (row + rows + reach) // bed.parts + 1,
            (col + cols + reach) // bed.parts + 1,
        )
        for k in range(lane, _LANES, lanes):
            put(parts, k, _commit(bed, start, whole, touched, bed_change, w, k, _LANES))
        _wait()
    if bed.parts > 1 and (bed.count[w] > 0 or _bladed(bed, pose[w, 1], w)):
        rows, cols = int(wp.ceil(0.4 / bed.cell)), int(wp.ceil(2.0 * _WIDTH / bed.cell))
        for k in range(lane, (rows + 1) * (cols + 1), lanes):
            t = float(k // (cols + 1)) / float(rows)
            y = _WIDTH * (float(k % (cols + 1)) / float(cols) - 0.5)
            point = _TIP + wp.vec3(-0.134 * t, y, -0.124 * t)
            _hold(bed, start, w, wp.transform_point(pose[w, 1], point))
        zone = _nearby(bed, pose[w, 1])
        if lane == 0:
            bed.zone[w] = zone
        _wait()
        row, col = zone[0] * bed.parts, zone[1] * bed.parts
        rows, cols = zone[2] * bed.parts - row, zone[3] * bed.parts - col
        for _ in range(bed.slides):
            for k in range(lane, rows * cols, lanes):
                i, j = row + k // cols, col + k % cols
                bed.soil[w, i - start[0], j - start[1]] = _ground(bed, w, i, j)
            _wait()
            for k in range(lane, rows * cols, lanes):
                _slide(bed, zone, start, w, row + k // cols, col + k % cols)
            _wait()
            _commit(bed, start, zone, zone, bed_change, w, lane, lanes)
            _wait()
        for k in range(lane, rows * cols, lanes):
            bed.steel[w, row + k // cols - start[0], col + k % cols - start[1]] = wp.inf
    if lane != 0:
        return
    total, resistance = wp.spatial_vector(), wp.spatial_vector()
    for axis in range(6):
        total[axis] = float(bed.felt[w, axis]) / _EXACT
        resistance[axis] = float(bed.felt[w, 6 + axis]) / _EXACT
    if moved:
        rise = wp.float32(0.0)
        for k in range(_LANES):
            rise += parts[k]
        volume = bed.dt * wp.dot(resistance, velocity[w, 1])
        if rise > 0.0 and volume > 0.0:
            total -= (rise / volume) * resistance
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


@wp.kernel
def _flatten(
    mask: wp.array(dtype=wp.bool), subcells: wp.array4d(dtype=float), uneven: wp.array(dtype=float)
):
    w, i, j, k = wp.tid()
    if mask[w]:
        subcells[w, i, j, k] = 0.0
        uneven[w] = 0.0


class Shell:
    def __init__(self, model, count, dx, dt, device, soil=SAND, tool=None):
        """A wide column is felt and moved in the parts its cutting tool keeps, or in its own."""
        parts = _parts(dx)
        cell = dx / parts
        dense = _samples(model, min(cell / 2, _YIELD_DEPTH / 3))
        panels = _panels(*dense, cell / 2)
        order = _curve(panels[0])
        points, areas, spans, probes, distinct = (values[order] for values in panels)
        steel = np.unique(dense[0].astype(np.float32), axis=0)
        self.steel = _steel(steel, count, device)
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
        shape = count, side * parts, side * parts
        self.bed = bed = _Bed()
        bed.dx, bed.dt, bed.cell, bed.parts = dx, dt, cell, parts
        bed.inverse = 1 / float(np.float32(cell))
        self._own = tool is None and parts > 1
        if self._own:
            n = round(20 / dx)
            bed.subcells = wp.zeros((count, n, n, _SAMPLES + 1), dtype=float, device=device)
            bed.uneven = wp.zeros(count, dtype=float, device=device)
        elif parts > 1:
            bed.subcells, bed.uneven = tool._subcells, tool.uneven
        bed.points, bed.areas, bed.stored = self.points, self.areas, self.stored
        bed.spans, bed.probes = self.spans, self.probes
        bed.distinct = wp.array(distinct, dtype=int, device=device)
        self.enclose()
        bed.stiffness = soil.stiffness
        bed.weight = soil.density * 9.81
        bed.friction = soil.steel_friction
        bed.adhesion = soil.adhesion
        bed.cohesion = soil.cohesion
        bed.elastic = soil.yield_pressure / soil.stiffness
        from hma.world.avalanche import _DIFFUSIVITY, _SLIP_DEPTH

        bed.rise = cell * (soil.friction + soil.cohesion / (soil.density * 9.81 * _SLIP_DEPTH))
        rate = _DIFFUSIVITY * dt / (2 * cell**2)
        bed.slides = math.ceil(8 * rate)
        bed.slide = rate / bed.slides * _UNITS
        lip = np.array(_TIP) + [[-0.134, -0.5 * _WIDTH, -0.124], [0, 0.5 * _WIDTH, 0]]
        bed.low = wp.vec3(*np.minimum(steel.min(axis=0), lip[0]))
        bed.high = wp.vec3(*np.maximum(steel.max(axis=0), lip[1]))
        bed.zone = wp.zeros(count, dtype=wp.vec4i, device=device)
        bed.flow = wp.zeros(shape, dtype=wp.vec2l, device=device)
        bed.depth = wp.zeros(shape, dtype=float, device=device)
        bed.relief = wp.zeros(shape, dtype=float, device=device)
        bed.steel = wp.full(shape, wp.inf, dtype=float, device=device)
        tops = side * parts // _SIDE + 2
        bed.tops = wp.zeros((count, tops, tops), dtype=float, device=device)
        bed.soil = wp.zeros(shape, dtype=float, device=device)
        bed.charged = wp.ones((count, len(bed.centre)), dtype=int, device=device)
        bed.blocks = wp.empty(bed.charged.size, dtype=wp.vec2i, device=device)
        bed.out = wp.zeros(shape, dtype=int, device=device)
        bed.gain = wp.zeros(shape, dtype=int, device=device)
        bed.busy = wp.ones(count, dtype=int, device=device)
        bed.has_stored = wp.zeros(count, dtype=int, device=device)
        bed.count = wp.zeros(count, dtype=int, device=device)
        bed.listed = wp.empty(self.stored.shape, dtype=int, device=device)
        bed.yields = wp.zeros(count, dtype=int, device=device)
        bed.yielding = wp.empty(self.stored.shape, dtype=int, device=device)
        bed.motion = wp.zeros(count, dtype=_Motion, device=device)
        bed.near = wp.zeros(count, dtype=int, device=device)
        bed.moved = wp.zeros(count, dtype=int, device=device)
        bed.felt = wp.zeros((count, 12), dtype=wp.int64, device=device)
        bed.sites = wp.empty(count, dtype=int, device=device)
        bed.dealt = wp.zeros(4, dtype=int, device=device)
        hands = count * math.ceil(len(points) / _WARP)
        bed.hands = wp.empty(hands, dtype=wp.vec2i, device=device)
        bed.probed = wp.empty(9 * hands, dtype=wp.vec3i, device=device)
        self._cuda = wp.get_device(device).is_cuda
        self._finders = min(_FINDERS, self.stored.size) if self._cuda else 1
        self._warps = min(_WARPS, hands) if self._cuda else 1

    def enclose(self):
        """Box the panels in blocks of neighbours, with how far one reaches from its centre."""
        bed, points = self.bed, self.points.numpy().astype(float)
        reach = np.linalg.norm(self.spans.numpy().reshape(-1, 6), axis=1)
        first = np.arange(0, len(points), _BLOCK)
        low, high = np.minimum.reduceat(points, first), np.maximum.reduceat(points, first)
        half = np.c_[0.5 * (high - low), np.maximum.reduceat(reach, first)]
        bed.centre = wp.array(0.5 * (low + high), dtype=wp.vec3, device=self.points.device)
        bed.half = wp.array(half, dtype=wp.vec4, device=self.points.device)

    def apply(self, height, compaction, pose, velocity, wrench):
        """Share the panels of all sites, so that one deep in soil does not keep others waiting."""
        bed, device, warps = self.bed, self.stored.device, self._warps
        bed.height, bed.compaction = height, compaction
        site = {"dim": len(self.stored), "block_dim": _LANES if self._cuda else 1, "device": device}
        warp = {"dim": warps, "block_dim": _WARP if self._cuda else 1, "device": device}
        wp.launch_tiled(_approach, inputs=[bed, pose, velocity, self._lo, self._hi], **site)
        wp.launch(_sift, self._finders, [bed, self._finders], device=device)
        wp.launch(_find, self._finders, [bed, self._finders], device=device)
        wp.launch(_deal, len(self.stored), [bed], device=device)
        wp.launch_tiled(_feel, inputs=[bed, warps], **warp)
        wp.launch_tiled(_dent, inputs=[bed, warps], **warp)
        wp.launch_tiled(_shift, inputs=[bed, pose, velocity, self.change, wrench], **site)

    def reset(self, mask=None):
        bed = self.bed
        bed.dealt.zero_()
        if mask is None:
            self.stored.zero_()
            bed.has_stored.zero_()
            if self._own:
                bed.subcells.zero_()
                bed.uneven.zero_()
        else:
            mask = np.asarray(mask)
            if mask.shape != (self.stored.shape[0],) or mask.dtype != np.bool_:
                raise ValueError("Expected one boolean per world")
            device = self.stored.device
            selected = wp.array(mask, dtype=wp.bool, device=device)
            args = [selected, self.stored, bed.has_stored]
            wp.launch(_reset, self.stored.shape, args, device=device)
            if self._own:
                args = [selected, bed.subcells, bed.uneven]
                wp.launch(_flatten, bed.subcells.shape, args, device=device)
        for array in (bed.flow, bed.depth, bed.relief, bed.out, bed.gain):
            array.zero_()
        bed.steel.fill_(wp.inf)
        bed.zone.zero_()
