"""Surface soil above repose diffuses downhill with an assumed 50 mm mobile layer.
Each pair exchanges loose mass in float32 height increments for a two-metre bed.

Wide columns exchange soil at contact-cell spacing. A continuing hillside can account for
part of the rise at a column edge. Around a bucket that reaches below the soil the shell
moves the contact cells, because only it knows their steel.
"""

import math

import numpy as np
import warp as wp

from hma.world.column import SAMPLES, SIDE, ground
from hma.world.column import parts as _parts
from hma.world.cutting import _TIP, _WIDTH
from hma.world.lanes import wait_block
from hma.world.material import SAND
from hma.world.shell import STEEL_BLOCK, STEEL_GROUP, Steel, _start

wp.set_module_options({"enable_backward": False})

_SLIP_DEPTH = 0.5
_DIFFUSIVITY = math.sqrt(9.81 * 0.05**3)
_UNITS = 2.0**23
_DIAGONAL = math.sqrt(2)
_REACH = 2.0
_CLEAR = 1.0e-4
_BLOCK = 16
_LANES = 256
_SLIDERS = 4096
_ACTIVE = 4096
_WHOLE = SAMPLES
_Strip = wp.types.vector(length=_BLOCK + 2, dtype=float)


@wp.struct
class _Slope:
    clock: wp.array(dtype=int)
    due: wp.array(dtype=int)
    busy: wp.array(dtype=int)
    zone: wp.array(dtype=wp.vec4i)
    height: wp.array3d(dtype=float)
    compaction: wp.array3d(dtype=float)
    surface: wp.array3d(dtype=wp.vec2)
    ceiling: wp.array3d(dtype=float)
    levels: wp.array3d(dtype=wp.vec2)
    has_ceiling: wp.array(dtype=int)
    dirty_ceiling: wp.array(dtype=int)
    window_max: wp.array(dtype=float)
    strips: wp.array2d(dtype=wp.vec3i)
    strip_count: wp.array(dtype=int)
    lo: wp.vec3
    hi: wp.vec3
    dx: float
    rise: float
    rate: float


@wp.struct
class _Fine:
    """The columns in which contact cells slide, listed at every pass."""

    relief: wp.array3d(dtype=float)
    subcells: wp.array4d(dtype=float)
    uneven: wp.array(dtype=float)
    steep: wp.array3d(dtype=int)
    listed: wp.array3d(dtype=int)
    columns: wp.array(dtype=wp.vec3i)
    count: wp.array(dtype=int)
    net: wp.array2d(dtype=int)
    out: wp.array2d(dtype=int)
    rise: float
    rate: float


@wp.func
def _aabb_world(pose: wp.transform, lo: wp.vec3, hi: wp.vec3):
    wlo = wp.vec3(wp.inf, wp.inf, wp.inf)
    whi = wp.vec3(-wp.inf, -wp.inf, -wp.inf)
    for k in range(8):
        pt = wp.vec3(
            lo[0] if (k & 1) == 0 else hi[0],
            lo[1] if (k & 2) == 0 else hi[1],
            lo[2] if (k & 4) == 0 else hi[2],
        )
        q = wp.transform_point(pose, pt)
        wlo = wp.min(wlo, q)
        whi = wp.max(whi, q)
    return wlo, whi


@wp.kernel
def _tick(s: _Slope, period: int):
    w = wp.tid()
    c = (s.clock[w] + 1) % period
    s.clock[w] = c
    if c == 0:
        s.due[0] = 1
        s.has_ceiling[w] = 0
        s.window_max[w] = -wp.inf
        s.strip_count[w] = 0


@wp.kernel
def _reset(s: _Slope, mask: wp.array(dtype=wp.bool)):
    w = wp.tid()
    if mask[w]:
        s.clock[w] = 0
        s.dirty_ceiling[w] = 1


@wp.kernel
def _rest(s: _Slope):
    w = wp.tid()
    if s.clock[w] == 0:
        s.dirty_ceiling[w] = 0


@wp.func
def _pair(levels: wp.vec2, h: float, other: float, rise: float):
    level = wp.max(h, other)
    if wp.abs(other - h) - rise > 0.0:
        return wp.vec2(wp.max(levels[0], level), wp.min(levels[1], level))
    return levels


@wp.func
def _steep(s: _Slope, w: int, i: int, j: int):
    """The highest and lowest level at which steel holds back a slide to or from a column."""
    levels = wp.vec2(-wp.inf, wp.inf)
    n = s.height.shape[1]
    if i < 0 or j < 0 or i >= n or j >= n:
        return levels
    a, b, c, d = wp.max(0, i - 1), wp.min(n - 1, i + 1), wp.max(0, j - 1), wp.min(n - 1, j + 1)
    h = s.height[w, i, j]
    h0, h1, h2, h3 = s.height[w, a, j], s.height[w, b, j], s.height[w, i, c], s.height[w, i, d]
    h4, h5, h6, h7 = s.height[w, a, c], s.height[w, a, d], s.height[w, b, c], s.height[w, b, d]
    low = wp.min(wp.min(wp.min(h0, h1), wp.min(h2, h3)), wp.min(wp.min(h4, h5), wp.min(h6, h7)))
    high = wp.max(wp.max(wp.max(h0, h1), wp.max(h2, h3)), wp.max(wp.max(h4, h5), wp.max(h6, h7)))
    if high - h > s.rise or h - low > s.rise:
        cross = s.rise * _DIAGONAL
        levels = _pair(levels, h, h0, s.rise)
        levels = _pair(levels, h, h1, s.rise)
        levels = _pair(levels, h, h2, s.rise)
        levels = _pair(levels, h, h3, s.rise)
        levels = _pair(levels, h, h4, cross)
        levels = _pair(levels, h, h5, cross)
        levels = _pair(levels, h, h6, cross)
        levels = _pair(levels, h, h7, cross)
    return levels


@wp.kernel
def _prep_ceiling(s: _Slope, pose: wp.array2d(dtype=wp.transform), parts: int):
    w, part, lane = wp.tid()
    lanes = parts * wp.block_dim()
    lane += part * wp.block_dim()
    if s.clock[w] != 0 or s.busy[w] == 0:
        return
    side = s.ceiling.shape[1]
    if s.dirty_ceiling[w] != 0:
        for k in range(lane, side * side, lanes):
            s.ceiling[w, k // side, k % side] = wp.inf
    n = s.height.shape[1]
    origin = _start(pose[w, 1], s.dx, n, side)
    lo, hi = _aabb_world(pose[w, 1], s.lo, s.hi)
    u0 = wp.max(0, int(wp.floor(lo[0] / s.dx + 0.5 * float(n))) - 2 - origin[0])
    u1 = wp.min(side - 1, int(wp.floor(hi[0] / s.dx + 0.5 * float(n))) + 2 - origin[0])
    v0 = wp.max(0, int(wp.floor(lo[1] / s.dx + 0.5 * float(n))) - 2 - origin[1])
    v1 = wp.min(side - 1, int(wp.floor(hi[1] / s.dx + 0.5 * float(n))) + 2 - origin[1])
    rows, cols = wp.max(0, u1 - u0 + 1), wp.max(0, v1 - v0 + 1)
    top = wp.float32(-wp.inf)
    for k in range(lane, rows * cols, lanes):
        u, v = u0 + k // cols, v0 + k % cols
        levels = _steep(s, w, origin[0] + u, origin[1] + v)
        s.levels[w, u, v] = levels
        top = wp.max(top, levels[0])
    if top > s.window_max[w]:
        wp.atomic_max(s.window_max, w, top)


@wp.func
def _lower(s: _Slope, w: int, u: int, v: int, z: float):
    """Whether steel at this height holds back a slide that the ceiling still lets through."""
    levels = s.levels[w, u, v]
    return z <= levels[0] and wp.max(z, levels[1]) < s.ceiling[w, u, v]


@wp.func
def _hold(s: _Slope, w: int, p: wp.vec3, origin: wp.vec2i):
    """Lower the ceiling of the column a point of steel stands in."""
    n, side = s.height.shape[1], s.ceiling.shape[1]
    i = int(wp.floor(p[0] / s.dx + 0.5 * float(n)))
    j = int(wp.floor(p[1] / s.dx + 0.5 * float(n)))
    if i >= 0 and j >= 0 and i < n and j < n:
        u = i - origin[0]
        v = j - origin[1]
        if u >= 0 and u < side and v >= 0 and v < side and _lower(s, w, u, v, p[2]):
            wp.atomic_min(s.ceiling, w, u, v, wp.max(p[2], s.levels[w, u, v][1]))
            return 1
    return 0


@wp.func
def _reaches(
    s: _Slope,
    w: int,
    bucket: wp.transform,
    turn: wp.mat33,
    centre: wp.vec3,
    half: wp.vec3,
    origin: wp.vec2i,
):
    """Whether steel in a box may still lower a ceiling."""
    p = wp.transform_point(bucket, centre)
    x = wp.dot(wp.abs(turn[0]), half) + _CLEAR
    y = wp.dot(wp.abs(turn[1]), half) + _CLEAR
    low = p[2] - wp.dot(wp.abs(turn[2]), half) - _CLEAR
    if low > s.window_max[w]:
        return False
    n, side = s.height.shape[1], s.ceiling.shape[1]
    i0 = int(wp.floor((p[0] - x) / s.dx + 0.5 * float(n)))
    i1 = int(wp.floor((p[0] + x) / s.dx + 0.5 * float(n)))
    j0 = int(wp.floor((p[1] - y) / s.dx + 0.5 * float(n)))
    j1 = int(wp.floor((p[1] + y) / s.dx + 0.5 * float(n)))
    if i1 - i0 > 1 or j1 - j0 > 1:
        return True
    for k in range(4):
        i, j = wp.where(k < 2, i0, i1), wp.where(k % 2 == 0, j0, j1)
        u, v = i - origin[0], j - origin[1]
        if i >= 0 and j >= 0 and i < n and j < n:
            if u >= 0 and u < side and v >= 0 and v < side and _lower(s, w, u, v, low):
                return True
    return False


@wp.kernel
def _steel(s: _Slope, pose: wp.array2d(dtype=wp.transform), steel: Steel):
    """Hold back soil with one point of every group of steel, then all that may reach lower."""
    w, part, lane = wp.tid()
    parts, lanes = steel.group_count.shape[1], wp.block_dim()
    if s.clock[w] != 0:
        return
    bucket = pose[w, 1]
    wlo, _ = _aabb_world(bucket, s.lo, s.hi)
    if wlo[2] - 1.0e-5 > s.window_max[w]:
        return
    origin = _start(bucket, s.dx, s.height.shape[1], s.ceiling.shape[1])
    rows = int(wp.ceil(0.4 / s.dx))
    cols = int(wp.ceil(2.0 * _WIDTH / s.dx))
    if lane == 0:
        steel.group_count[w, part] = 0
        steel.block_count[w, part] = 0
    hit = wp.int32(0)
    for k in range(part * lanes + lane, (rows + 1) * (cols + 1), parts * lanes):
        t = float(k // (cols + 1)) / float(rows)
        y = _WIDTH * (float(k % (cols + 1)) / float(cols) - 0.5)
        point = _TIP + wp.vec3(-0.134 * t, y, -0.124 * t)
        hit |= _hold(s, w, wp.transform_point(bucket, point), origin)
    groups, blocks = steel.group_centre.shape[0], steel.centre.shape[0]
    for g in range(part + parts * lane, groups, parts * lanes):
        point = steel.points[g * STEEL_GROUP * STEEL_BLOCK]
        hit |= _hold(s, w, wp.transform_point(bucket, point), origin)
    wait_block()
    turn = wp.quat_to_matrix(wp.transform_get_rotation(bucket))
    for g in range(part + parts * lane, groups, parts * lanes):
        if _reaches(s, w, bucket, turn, steel.group_centre[g], steel.group_half[g], origin):
            steel.groups[w, part, wp.atomic_add(steel.group_count, w, part, 1)] = g
    wait_block()
    for k in range(lane, STEEL_GROUP * steel.group_count[w, part], lanes):
        b = steel.groups[w, part, k // STEEL_GROUP] * STEEL_GROUP + k % STEEL_GROUP
        if b < blocks and _reaches(s, w, bucket, turn, steel.centre[b], steel.half[b], origin):
            steel.blocks[w, part, wp.atomic_add(steel.block_count, w, part, 1)] = b
    wait_block()
    for k in range(lane, STEEL_BLOCK * steel.block_count[w, part], lanes):
        b = steel.blocks[w, part, k // STEEL_BLOCK]
        point = steel.points[b * STEEL_BLOCK + k % STEEL_BLOCK]
        hit |= _hold(s, w, wp.transform_point(bucket, point), origin)
    if hit != 0:
        s.has_ceiling[w] = 1


@wp.func
def _negative_zero(h: float):
    return h == 0.0 and 1.0 / h < 0.0


@wp.func
def _ceil_at(s: _Slope, w: int, i: int, j: int, origin: wp.vec2i):
    side = s.ceiling.shape[1]
    u = i - origin[0]
    v = j - origin[1]
    if u >= 0 and u < side and v >= 0 and v < side:
        return s.ceiling[w, u, v]
    return wp.inf


@wp.func
def _window(s: _Slope, pose: wp.array2d(dtype=wp.transform), w: int):
    if s.has_ceiling[w] == 0:
        return wp.vec2i(0, 0)
    return _start(pose[w, 1], s.dx, s.height.shape[1], s.ceiling.shape[1])


@wp.func
def _within(zone: wp.vec4i, i: int, j: int):
    return i >= zone[0] and j >= zone[1] and i < zone[2] and j < zone[3]


@wp.func
def _slide(s: _Slope, w: int, i: int, j: int, h: float, origin: wp.vec2i):
    incoming = wp.int32(0)
    outgoing = wp.int32(0)
    c = wp.float32(0.0)
    c_loaded = wp.int32(0)
    zone = s.zone[w]
    fine = s.busy[w] != 0 and _within(zone, i, j)
    for x in range(wp.max(0, i - 1), wp.min(i + 2, s.height.shape[1])):
        for y in range(wp.max(0, j - 1), wp.min(j + 2, s.height.shape[2])):
            hn = s.height[w, x, y]
            delta = hn - h
            diagonal = x != i and y != j
            excess = wp.abs(delta) - s.rise * (_DIAGONAL if diagonal else 1.0)
            if excess > 0.0:
                if fine and _within(zone, x, y):
                    continue
                if s.has_ceiling[w] != 0:
                    c0 = _ceil_at(s, w, i, j, origin)
                    c1 = _ceil_at(s, w, x, y, origin)
                    if wp.min(c0, c1) <= wp.max(h, hn):
                        continue
                if delta > 0.0:
                    if c_loaded == 0:
                        c = s.compaction[w, i, j]
                        c_loaded = 1
                    receiver = c
                else:
                    receiver = s.compaction[w, x, y]
                excess = wp.min(excess, wp.max(0.0, wp.abs(delta) - 0.5 * receiver))
                amount = int(wp.round(excess * s.rate * (0.5 if diagonal else 1.0)))
                if delta > 0.0:
                    incoming += amount
                else:
                    outgoing += amount
    if incoming > 0 or outgoing > 0:
        if c_loaded == 0:
            c = s.compaction[w, i, j]
        if outgoing > 0:
            released = wp.min(c, wp.round(float(outgoing) * c / (2.0 + h + c)) / _UNITS)
            c -= released
            h += released
        s.surface[w, i, j] = wp.vec2(h + float(incoming - outgoing) / _UNITS, c)
        return 1
    return 0


@wp.func
def _settle(s: _Slope, w: int, i: int, j: int, h: float, origin: wp.vec2i):
    if _slide(s, w, i, j, h, origin) != 0:
        return 1
    if _negative_zero(h):
        s.surface[w, i, j] = wp.vec2(0.0, s.compaction[w, i, j])
        return 1
    return 0


@wp.func
def _mark(s: _Slope, w: int, i: int, j: int, bits: int):
    if bits != 0:
        s.strips[w, wp.atomic_add(s.strip_count, w, 1)] = wp.vec3i(i, j, bits)


@wp.func
def _uneven(
    s: _Slope,
    a0: float,
    b0: float,
    c0: float,
    a1: float,
    b1: float,
    c1: float,
    a2: float,
    b2: float,
    c2: float,
):
    """Whether soil at b1 may slide to or from one of its eight neighbours."""
    lo = wp.min(wp.min(wp.min(a0, b0), wp.min(c0, a1)), wp.min(wp.min(c1, a2), wp.min(b2, c2)))
    hi = wp.max(wp.max(wp.max(a0, b0), wp.max(c0, a1)), wp.max(wp.max(c1, a2), wp.max(b2, c2)))
    return hi - b1 > s.rise or b1 - lo > s.rise or _negative_zero(b1)


@wp.func
def _store(
    s: _Slope,
    w: int,
    lane: int,
    step: wp.vec2i,
    with_pose: int,
    lanes: int,
    bed_change: wp.array(dtype=wp.float64),
):
    """Write the moved soil back once every column has been compared."""
    if lane == 0 and with_pose != 0:
        s.dirty_ceiling[w] = s.has_ceiling[w]
    slid = wp.float64(0.0)
    for k in range(lane, s.strip_count[w], lanes):
        strip = s.strips[w, k]
        for bit in range(_BLOCK):
            if (strip[2] & (1 << bit)) != 0:
                i, j = strip[0] + bit * step[0], strip[1] + bit * step[1]
                updated = s.surface[w, i, j]
                slid += wp.float64(updated[0]) - wp.float64(s.height[w, i, j])
                slid += wp.float64(updated[1]) - wp.float64(s.compaction[w, i, j])
                s.height[w, i, j] = updated[0]
                s.compaction[w, i, j] = updated[1]
    if bed_change and slid != wp.float64(0.0):
        wp.atomic_add(bed_change, w, slid)


@wp.kernel
def _relax_cuda(
    s: _Slope,
    pose: wp.array2d(dtype=wp.transform),
    with_pose: int,
    bed_change: wp.array(dtype=wp.float64),
):
    w, lane = wp.tid()
    if s.clock[w] != 0:
        return
    n, m = s.height.shape[1], s.height.shape[2]
    origin = _window(s, pose, w)
    for k in range(lane, (n + _BLOCK - 1) // _BLOCK * m, wp.block_dim()):
        i0, j = k // m * _BLOCK, k % m
        jm, jp = wp.max(0, j - 1), wp.min(m - 1, j + 1)
        a, b, c = _Strip(), _Strip(), _Strip()
        for r in range(_BLOCK // 2 + 1):
            for half in range(2):
                q = r + half * (_BLOCK // 2 + 1)
                i = wp.clamp(i0 + q - 1, 0, n - 1)
                a[q] = s.height[w, i, jm]
                b[q] = s.height[w, i, j]
                c[q] = s.height[w, i, jp]
        steep = wp.int32(0)
        for r in range(_BLOCK):
            above = _uneven(
                s, a[r], b[r], c[r], a[r + 1], b[r + 1], c[r + 1], a[r + 2], b[r + 2], c[r + 2]
            )
            if above and i0 + r < n:
                steep |= 1 << r
        bits = wp.int32(0)
        for r in range(wp.where(steep != 0, _BLOCK, 0)):
            if steep & (1 << r):
                bits |= _settle(s, w, i0 + r, j, s.height[w, i0 + r, j], origin) << r
        _mark(s, w, i0, j, bits)
    wait_block()
    _store(s, w, lane, wp.vec2i(1, 0), with_pose, wp.block_dim(), bed_change)


@wp.kernel
def _relax_cpu(s: _Slope, pose: wp.array2d(dtype=wp.transform)):
    w, i = wp.tid()
    if s.clock[w] != 0:
        return
    n = s.height.shape[2]
    im = wp.max(0, i - 1)
    ip = wp.min(s.height.shape[1] - 1, i + 1)
    a0 = s.height[w, im, 0]
    b0 = s.height[w, i, 0]
    c0 = s.height[w, ip, 0]
    a1 = a0
    b1 = b0
    c1 = c0
    origin = _window(s, pose, w)
    for block in range((n + _BLOCK - 1) // _BLOCK):
        j0 = block * _BLOCK
        bits = wp.int32(0)
        for j in range(j0, wp.min(j0 + _BLOCK, n)):
            after = wp.min(n - 1, j + 1)
            a2 = s.height[w, im, after]
            b2 = s.height[w, i, after]
            c2 = s.height[w, ip, after]
            if _uneven(s, a0, b0, c0, a1, b1, c1, a2, b2, c2):
                bits |= _settle(s, w, i, j, b1, origin) << (j - j0)
            a0, b0, c0 = a1, b1, c1
            a1, b1, c1 = a2, b2, c2
        _mark(s, w, i, j0, bits)


@wp.kernel
def _commit(s: _Slope, with_pose: int, bed_change: wp.array(dtype=wp.float64)):
    w = wp.tid()
    if s.clock[w] == 0:
        _store(s, w, 0, wp.vec2i(0, 1), with_pose, 1, bed_change)


@wp.kernel
def _survey(s: _Slope, f: _Fine):
    """Find the columns whose contact cells stand at different heights."""
    w, i, j = wp.tid()
    if s.clock[w] != 0:
        return
    low, high = wp.float32(wp.inf), wp.float32(-wp.inf)
    for k in range(SAMPLES):
        h = f.subcells[w, i, j, k]
        low, high = wp.min(low, h), wp.max(high, h)
    f.relief[w, i, j] = high - low
    f.steep[w, i, j] = 0
    f.listed[w, i, j] = -1


@wp.func
def _background(s: _Slope, f: _Fine, w: int, high: wp.vec2i, low: wp.vec2i):
    """Unresolved rise between centres along a continuing slope.

    Limit the gradient to the smaller rise on either side of the edge. The two outer
    contact cells are one cell apart, so only the remaining distance can hide a slope.
    Subtract relief already resolved within either column.
    """
    i, j, x, y = high[0], high[1], low[0], low[1]
    if i == x and j == y:
        return 0.0
    limit = (s.rise - f.rise) * wp.where(i != x and j != y, _DIAGONAL, 1.0)
    relief = wp.max(f.relief[w, i, j], f.relief[w, x, y])
    if relief >= limit:
        return 0.0
    a, b = s.height[w, i, j], s.height[w, x, y]
    slope = a - b
    u, v = 2 * i - x, 2 * j - y
    n = s.height.shape[1]
    if u >= 0 and v >= 0 and u < n and v < n:
        slope = wp.min(slope, s.height[w, u, v] - a)
    u, v = 2 * x - i, 2 * y - j
    if u >= 0 and v >= 0 and u < n and v < n:
        slope = wp.min(slope, b - s.height[w, u, v])
    return wp.max(0.0, wp.min(limit, slope * (1.0 - 1.0 / float(SIDE))) - relief)


@wp.func
def _free(s: _Slope, w: int, i: int, j: int, x: int, y: int):
    zone = s.zone[w]
    return not (s.busy[w] != 0 and _within(zone, i, j) and _within(zone, x, y))


@wp.func
def _level(s: _Slope, f: _Fine, w: int, row: int, col: int):
    return ground(s.height, f.subcells, SIDE, w, row, col)


@wp.func
def _amount(
    s: _Slope, f: _Fine, w: int, high: wp.vec2i, low: wp.vec2i, drop: float, diagonal: bool
):
    """What slides down between two contact cells in a sweep, into the column at low."""
    excess = drop - f.rise * wp.where(diagonal, _DIAGONAL, 1.0)
    if excess <= 0.0:
        return 0
    excess -= _background(s, f, w, high, low)
    if excess <= 0.0:
        return 0
    excess = wp.min(excess, wp.max(0.0, drop - 0.5 * s.compaction[w, low[0], low[1]]))
    return _WHOLE * int(wp.round(excess * f.rate * wp.where(diagonal, 0.5, 1.0)))


@wp.kernel
def _find(s: _Slope, f: _Fine):
    """Mark the columns with a contact cell steep enough for soil to slide."""
    w, i, j = wp.tid()
    if s.clock[w] != 0:
        return
    n = s.height.shape[1]
    h = s.height[w, i, j]
    near = f.relief[w, i, j] > 0.0
    for x in range(wp.max(0, i - 1), wp.min(i + 2, n)):
        for y in range(wp.max(0, j - 1), wp.min(j + 2, n)):
            near = near or f.relief[w, x, y] > 0.0 or wp.abs(s.height[w, x, y] - h) > f.rise
    if not near:
        return
    for k in range(SAMPLES):
        row, col = i * SIDE + k // SIDE, j * SIDE + k % SIDE
        local = _level(s, f, w, row, col)
        for q in range(9):
            u, v = row + q // 3 - 1, col + q % 3 - 1
            if q == 4 or u < 0 or v < 0 or u >= n * SIDE or v >= n * SIDE:
                continue
            other = _level(s, f, w, u, v)
            x, y = u // SIDE, v // SIDE
            low = wp.where(other < local, wp.vec2i(x, y), wp.vec2i(i, j))
            high = wp.where(other < local, wp.vec2i(i, j), wp.vec2i(x, y))
            if _amount(s, f, w, high, low, wp.abs(other - local), q % 2 == 0) > 0:
                if _free(s, w, i, j, x, y):
                    f.steep[w, i, j] = 1
                    return


@wp.kernel
def _list(s: _Slope, f: _Fine):
    """List the steep columns and those around them. What finds no room waits for the next pass."""
    w, i, j = wp.tid()
    if s.clock[w] != 0:
        return
    n = s.height.shape[1]
    near = wp.int32(0)
    for x in range(wp.max(0, i - 1), wp.min(i + 2, n)):
        for y in range(wp.max(0, j - 1), wp.min(j + 2, n)):
            near |= f.steep[w, x, y]
    if near != 0:
        slot = wp.atomic_add(f.count, 0, 1)
        if slot < f.columns.shape[0]:
            f.columns[slot] = wp.vec3i(w, i, j)
            f.listed[w, i, j] = slot


@wp.kernel
def _compare(s: _Slope, f: _Fine, lanes: int):
    """Work out what every listed contact cell gains and loses, in whole units of its column."""
    n = s.height.shape[1]
    for slot in range(wp.tid(), wp.min(f.count[0], f.columns.shape[0]), lanes):
        at = f.columns[slot]
        w, i, j = at[0], at[1], at[2]
        for k in range(SAMPLES):
            row, col = i * SIDE + k // SIDE, j * SIDE + k % SIDE
            h = _level(s, f, w, row, col)
            incoming, outgoing = wp.int32(0), wp.int32(0)
            for q in range(9):
                u, v = row + q // 3 - 1, col + q % 3 - 1
                if q == 4 or u < 0 or v < 0 or u >= n * SIDE or v >= n * SIDE:
                    continue
                other = _level(s, f, w, u, v)
                x, y = u // SIDE, v // SIDE
                low = wp.where(other < h, wp.vec2i(x, y), wp.vec2i(i, j))
                high = wp.where(other < h, wp.vec2i(i, j), wp.vec2i(x, y))
                amount = _amount(s, f, w, high, low, wp.abs(other - h), q % 2 == 0)
                if amount == 0 or f.listed[w, x, y] < 0 or not _free(s, w, i, j, x, y):
                    continue
                if other < h:
                    outgoing += amount
                else:
                    incoming += amount
            f.net[slot, k] = incoming - outgoing
            f.out[slot, k] = outgoing


@wp.kernel
def _move(s: _Slope, f: _Fine, lanes: int, bed_change: wp.array(dtype=wp.float64)):
    """Move the compared soil. Soil that leaves loosens as it does between whole columns."""
    for slot in range(wp.tid(), wp.min(f.count[0], f.columns.shape[0]), lanes):
        at = f.columns[slot]
        w, i, j = at[0], at[1], at[2]
        net, loss, moved = wp.int32(0), wp.int32(0), wp.int32(0)
        for k in range(SAMPLES):
            net += f.net[slot, k]
            loss += f.out[slot, k]
            moved |= f.net[slot, k] | f.out[slot, k]
        if moved == 0:
            continue
        h = s.height[w, i, j]
        c = s.compaction[w, i, j]
        released = wp.float32(0.0)
        if loss > 0:
            lost = float(loss) / float(SAMPLES)
            released = wp.min(c, wp.round(lost * c / (2.0 + h + c)) / _UNITS)
        level = h + released + float(net // SAMPLES) / _UNITS
        peak, base = wp.float32(-wp.inf), wp.float32(wp.inf)
        for k in range(SAMPLES):
            row, col = i * SIDE + k // SIDE, j * SIDE + k % SIDE
            local = _level(s, f, w, row, col) + float(f.net[slot, k]) / _UNITS
            if released > 0.0:
                local += released * float(SAMPLES) * float(f.out[slot, k]) / float(loss)
            f.subcells[w, i, j, k] = local
            peak, base = wp.max(peak, local), wp.min(base, local)
        f.relief[w, i, j] = peak - base
        slid = wp.float64(level) - wp.float64(h)
        slid += wp.float64(c - released) - wp.float64(c)
        f.subcells[w, i, j, SAMPLES] = level
        s.height[w, i, j] = level
        s.compaction[w, i, j] = c - released
        if peak - level > f.uneven[w]:
            wp.atomic_max(f.uneven, w, peak - level)
        if bed_change and slid != wp.float64(0.0):
            wp.atomic_add(bed_change, w, slid)


class Avalanche:
    def __init__(self, count, dx, dt, device, soil=SAND, bounds=None, zone=None, tool=None):
        """Slides between the columns of a zone are left to the one who sets it.

        A cutting tool brings the contact cells it keeps within wide columns.
        """
        self.device = wp.get_device(device)
        self.clock = wp.zeros(count, dtype=int, device=self.device)
        n = round(20 / dx)
        lo, hi = ([-_REACH] * 3, [_REACH] * 3) if bounds is None else bounds
        lip = np.array(_TIP) + [[-0.134, -0.5 * _WIDTH, -0.124], [0, 0.5 * _WIDTH, 0]]
        lo, hi = np.minimum(lo, lip[0]), np.maximum(hi, lip[1])
        reach = np.linalg.norm(np.maximum(np.abs(lo), np.abs(hi)))
        side = min(n, 2 * math.ceil(reach / dx) + 5)
        self._dirty_ceiling = wp.zeros(count, dtype=int, device=self.device)
        self.busy = wp.ones(count, dtype=int, device=self.device)
        self._dummy_pose = wp.zeros((count, 2), dtype=wp.transform, device=self.device)
        hz = 32 if dx >= 0.1 else 64 if dx >= 0.05 else 256
        self.period = max(1, round(1 / (dt * hz)))
        self._slope = s = _Slope()
        s.busy = self.busy
        s.zone = wp.zeros(count, dtype=wp.vec4i, device=self.device) if zone is None else zone
        s.clock, s.dirty_ceiling = self.clock, self._dirty_ceiling
        s.due = wp.zeros(1, dtype=int, device=self.device)
        s.surface = wp.empty((count, n, n), dtype=wp.vec2, device=self.device)
        self.ceiling = wp.full((count, side, side), wp.inf, dtype=float, device=self.device)
        s.ceiling = self.ceiling
        s.levels = wp.empty(self.ceiling.shape, dtype=wp.vec2, device=self.device)
        s.has_ceiling = wp.zeros(count, dtype=int, device=self.device)
        s.window_max = wp.full(count, value=-wp.inf, dtype=float, device=self.device)
        strips = math.ceil(n / _BLOCK) * n
        s.strips = wp.empty((count, strips), dtype=wp.vec3i, device=self.device)
        s.strip_count = wp.zeros(count, dtype=int, device=self.device)
        s.lo, s.hi, s.dx = wp.vec3(*lo), wp.vec3(*hi), dx
        s.rise = dx * (soil.friction + soil.cohesion / (soil.density * 9.81 * _SLIP_DEPTH))
        s.rate = min(1 / 8, _DIFFUSIVITY * self.period * dt / (2 * dx**2)) * _UNITS
        self.change = None
        self._lanes = _LANES if self.device.is_cuda else 1
        self.cells = None
        if tool is not None and _parts(dx) > 1:
            self._divide(tool, soil, dt)

    def _divide(self, tool, soil, dt):
        s, device = self._slope, self.device
        shape = count, n, _ = s.surface.shape
        self.cells = f = _Fine()
        f.subcells, f.uneven = tool._subcells, tool.uneven
        f.relief = wp.zeros(shape, dtype=float, device=device)
        f.steep = wp.zeros(shape, dtype=int, device=device)
        f.listed = wp.empty(shape, dtype=int, device=device)
        room = count * min(n * n, _ACTIVE)
        f.columns = wp.empty(room, dtype=wp.vec3i, device=device)
        f.count = wp.zeros(1, dtype=int, device=device)
        f.net = wp.empty((room, SAMPLES), dtype=int, device=device)
        f.out = wp.empty_like(f.net)
        cell = s.dx / SIDE
        rate = _DIFFUSIVITY * self.period * dt / (2 * cell**2)
        self.sweeps = math.ceil(8 * rate)
        f.rise = s.rise / SIDE
        f.rate = rate / self.sweeps * _UNITS / _WHOLE
        self._sliders = min(_SLIDERS, room) if device.is_cuda else 1

    def apply(self, height, compaction, pose=None, steel=None):
        self.tick()
        if pose is not None:
            self.steel(height, pose, steel)
        self.relax(height, compaction, pose)

    def _launch(self, kernel, shape, *args):
        wp.launch(kernel, shape, [self._slope, *args], device=self.device)

    def tick(self):
        self._slope.due.zero_()
        self._launch(_tick, self.clock.shape, self.period)

    def steel(self, height, pose, steel):
        """Hold back the soil under the bucket's steel, unless its zone does so cell by cell."""
        if self.cells is not None:
            return
        self._slope.height, self._slope.busy = height, self.busy
        shape = {"dim": steel.group_count.shape, "block_dim": self._lanes, "device": self.device}
        parts = steel.group_count.shape[1]
        wp.launch_tiled(_prep_ceiling, inputs=[self._slope, pose, parts], **shape)
        wp.launch_tiled(_steel, inputs=[self._slope, pose, steel], **shape)

    def relax(self, height, compaction, pose=None):
        """Let slopes above repose run."""
        count, n, _ = height.shape
        self._slope.height, self._slope.compaction = height, compaction
        self._slope.busy = self.busy
        active = self._dummy_pose if pose is None else pose
        inputs = [self._slope, active, int(pose is not None), self.change]
        if self.cells is not None:
            self.cells.count.zero_()
            wp.capture_if(self._slope.due, on_true=self._look)
            wp.capture_if(self.cells.count, on_true=self._run)
            return
        if self.device.is_cuda:
            shape = {"dim": count, "block_dim": _LANES, "device": self.device}
            wp.launch_tiled(_relax_cuda, inputs=inputs, **shape)
        else:
            self._launch(_relax_cpu, (count, n), active)
            self._launch(_commit, count, *inputs[2:])

    def _look(self):
        self._launch(_rest, self.clock.shape)
        for kernel in (_survey, _find, _list):
            self._launch(kernel, self._slope.height.shape, self.cells)

    def _run(self):
        """Let the listed contact cells slide for as long as whole columns do in a pass."""
        for _ in range(self.sweeps):
            self._launch(_compare, self._sliders, self.cells, self._sliders)
            self._launch(_move, self._sliders, self.cells, self._sliders, self.change)

    def reset(self, mask=None):
        if mask is None:
            self._dirty_ceiling.fill_(1)
            self.clock.zero_()
            return
        if not isinstance(mask, np.ndarray) or mask.shape != self.clock.shape or mask.dtype != bool:
            raise ValueError("Expected one boolean per world")
        selected = wp.array(mask, dtype=wp.bool, device=self.device)
        self._launch(_reset, self.clock.shape, selected)
