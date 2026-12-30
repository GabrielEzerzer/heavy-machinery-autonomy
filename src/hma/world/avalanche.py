"""Surface soil above repose diffuses downhill with an assumed 50 mm mobile layer.
Each pair exchanges loose mass in float32 height increments for a two-metre bed.
"""

import math

import numpy as np
import warp as wp

from hma.world.cutting import _TIP, _WIDTH
from hma.world.lanes import wait_block
from hma.world.material import SAND
from hma.world.shell import STEEL_BLOCK, Steel, _start

wp.set_module_options({"enable_backward": False})

_SLIP_DEPTH = 0.5
_DIFFUSIVITY = math.sqrt(9.81 * 0.05**3)
_UNITS = 2.0**23
_DIAGONAL = math.sqrt(2)
_REACH = 2.0
_CLEAR = 1.0e-4
_BLOCK = 16
_LANES = 256
_Strip = wp.types.vector(length=_BLOCK + 2, dtype=float)
_Points = wp.types.matrix(shape=(STEEL_BLOCK, 3), dtype=float)
_Places = wp.types.vector(length=STEEL_BLOCK, dtype=int)
_Heights = wp.types.vector(length=STEEL_BLOCK, dtype=float)
_Corners = wp.types.matrix(shape=(STEEL_BLOCK, 4), dtype=float)


@wp.struct
class _Slope:
    clock: wp.array(dtype=int)
    busy: wp.array(dtype=int)
    height: wp.array3d(dtype=float)
    compaction: wp.array3d(dtype=float)
    surface: wp.array3d(dtype=wp.vec2)
    ceiling: wp.array3d(dtype=float)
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
def _prep_ceiling(s: _Slope, pose: wp.array2d(dtype=wp.transform), lanes: int):
    w, lane = wp.tid()
    if s.clock[w] != 0 or s.busy[w] == 0:
        return
    side = s.ceiling.shape[1]
    if s.dirty_ceiling[w] != 0:
        for k in range(lane, side * side, lanes):
            s.ceiling[w, k // side, k % side] = wp.inf
    n = s.height.shape[1]
    wlo, whi = _aabb_world(pose[w, 1], s.lo, s.hi)
    i0 = wp.clamp(int(wp.floor(wlo[0] / s.dx + 0.5 * float(n))) - 2, 0, n - 1)
    i1 = wp.clamp(int(wp.floor(whi[0] / s.dx + 0.5 * float(n))) + 2, 0, n - 1)
    j0 = wp.clamp(int(wp.floor(wlo[1] / s.dx + 0.5 * float(n))) - 2, 0, n - 1)
    j1 = wp.clamp(int(wp.floor(whi[1] / s.dx + 0.5 * float(n))) + 2, 0, n - 1)
    rows = i1 - i0 + 1
    cols = j1 - j0 + 1
    top = wp.float32(-wp.inf)
    for k in range(lane, rows * cols, lanes):
        i = i0 + k // cols
        j = j0 + k % cols
        top = wp.max(top, s.height[w, i, j])
    if top > s.window_max[w]:
        wp.atomic_max(s.window_max, w, top)


@wp.func
def _column(s: _Slope, p: wp.vec3, top: float, origin: wp.vec2i):
    """Which column of the window a point of steel stands in, or -1 if it holds back no soil."""
    n, side = s.height.shape[1], s.ceiling.shape[1]
    i = int(wp.floor(p[0] / s.dx + 0.5 * float(n)))
    j = int(wp.floor(p[1] / s.dx + 0.5 * float(n)))
    u, v = i - origin[0], j - origin[1]
    if i >= 0 and j >= 0 and i < n and j < n and p[2] <= top:
        if u >= 0 and u < side and v >= 0 and v < side:
            return u * side + v
    return -1


@wp.func
def _hold(s: _Slope, w: int, points: _Points, top: float, origin: wp.vec2i):
    """Lower the ceiling of the columns that a few points of steel stand in, read together."""
    side = s.ceiling.shape[1]
    at, held = _Places(), _Heights()
    for k in range(STEEL_BLOCK):
        at[k] = _column(s, points[k], top, origin)
        c = wp.max(0, at[k])
        held[k] = s.ceiling[w, c // side, c % side]
    hit = wp.int32(0)
    for k in range(STEEL_BLOCK):
        c = at[k]
        if c >= 0:
            hit = 1
            if points[k][2] < held[k]:
                wp.atomic_min(s.ceiling, w, c // side, c % side, points[k][2])
    return hit


@wp.struct
class _Boxes:
    """The columns under a few boxes of steel and how low the boxes reach."""

    low: _Heights
    rows: _Places
    cols: _Places
    more: _Places


@wp.func
def _over(s: _Slope, p: wp.vec3, reach: wp.vec3):
    """The first column under a box, and one bit each if it also covers the next row or column."""
    n = s.height.shape[1]
    i0 = int(wp.floor((p[0] - reach[0]) / s.dx + 0.5 * float(n)))
    i1 = int(wp.floor((p[0] + reach[0]) / s.dx + 0.5 * float(n)))
    j0 = int(wp.floor((p[1] - reach[1]) / s.dx + 0.5 * float(n)))
    j1 = int(wp.floor((p[1] + reach[1]) / s.dx + 0.5 * float(n)))
    more = i1 - i0 + 2 * (j1 - j0)
    return wp.vec3i(i0, j0, wp.where(i1 - i0 > 1 or j1 - j0 > 1, 4, more))


@wp.func
def _spare(s: _Slope, w: int, boxes: _Boxes, top: float, origin: wp.vec2i):
    """Which boxes are above the soil or no lower than what their columns already hold."""
    n, side = s.height.shape[1], s.ceiling.shape[1]
    lowest = _Corners()
    for k in range(STEEL_BLOCK):
        more = boxes.more[k]
        for q in range(4):
            i, j = boxes.rows[k] + (q & more & 1), boxes.cols[k] + ((q & more) >> 1)
            u, v = i - origin[0], j - origin[1]
            inside = i >= 0 and j >= 0 and i < n and j < n
            inside = inside and u >= 0 and u < side and v >= 0 and v < side
            held = s.ceiling[w, wp.clamp(u, 0, side - 1), wp.clamp(v, 0, side - 1)]
            lowest[k, q] = wp.where(inside, held, -wp.inf)
    bits = wp.int32(0)
    for k in range(STEEL_BLOCK):
        low = boxes.low[k]
        high = wp.max(wp.max(lowest[k, 0], lowest[k, 1]), wp.max(lowest[k, 2], lowest[k, 3]))
        if low > top or (boxes.more[k] < 4 and not high > low):
            bits |= 1 << k
    return bits


@wp.kernel
def _steel(s: _Slope, pose: wp.array2d(dtype=wp.transform), steel: Steel, lanes: int):
    """Take one point of every block of steel, then the blocks that may still reach lower.

    A group of blocks above all the soil is left out at once.
    """
    w, lane = wp.tid()
    if s.clock[w] != 0:
        return
    bucket = pose[w, 1]
    top = s.window_max[w]
    wlo, _ = _aabb_world(bucket, s.lo, s.hi)
    if wlo[2] - 1.0e-5 > top:
        return
    origin = _start(bucket, s.dx, s.height.shape[1], s.ceiling.shape[1])
    rows = int(wp.ceil(0.4 / s.dx))
    cols = int(wp.ceil(2.0 * _WIDTH / s.dx))
    hit = wp.int32(0)
    points = _Points()
    lip = (rows + 1) * (cols + 1)
    for first in range(lane, lip, STEEL_BLOCK * lanes):
        for q in range(STEEL_BLOCK):
            k = wp.min(first + q * lanes, lip - 1)
            t = float(k // (cols + 1)) / float(rows)
            y = _WIDTH * (float(k % (cols + 1)) / float(cols) - 0.5)
            point = _TIP + wp.vec3(-0.134 * t, y, -0.124 * t)
            points[q] = wp.transform_point(bucket, point)
        hit |= _hold(s, w, points, top, origin)
    groups = steel.group_centre.shape[0]
    turn = wp.quat_to_matrix(wp.transform_get_rotation(bucket))
    ax, ay, az = wp.abs(turn[0]), wp.abs(turn[1]), wp.abs(turn[2])
    clear = wp.vec3(_CLEAR, _CLEAR, _CLEAR)
    for g in range(lane, groups, lanes):
        reach = wp.dot(az, steel.group_half[g]) + _CLEAR
        if wp.transform_point(bucket, steel.group_centre[g])[2] - reach > top:
            continue
        first = g * STEEL_BLOCK
        for q in range(STEEL_BLOCK):
            point = steel.points[(first + q) * STEEL_BLOCK + STEEL_BLOCK // 2]
            points[q] = wp.transform_point(bucket, point)
        hit |= _hold(s, w, points, top, origin)
    for g in range(lane, groups, lanes):
        reach = wp.dot(az, steel.group_half[g]) + _CLEAR
        if wp.transform_point(bucket, steel.group_centre[g])[2] - reach > top:
            continue
        first = g * STEEL_BLOCK
        boxes = _Boxes()
        for q in range(STEEL_BLOCK):
            e = steel.half[first + q]
            around = wp.vec3(wp.dot(ax, e), wp.dot(ay, e), wp.dot(az, e)) + clear
            place = wp.transform_point(bucket, steel.centre[first + q])
            over = _over(s, place, around)
            boxes.low[q] = place[2] - around[2]
            boxes.rows[q] = over[0]
            boxes.cols[q] = over[1]
            boxes.more[q] = over[2]
        spare = _spare(s, w, boxes, top, origin)
        for q in range(STEEL_BLOCK):
            if spare & (1 << q):
                continue
            for k in range(STEEL_BLOCK):
                point = steel.points[(first + q) * STEEL_BLOCK + k]
                points[k] = wp.transform_point(bucket, point)
            hit |= _hold(s, w, points, top, origin)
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
def _slide(s: _Slope, w: int, i: int, j: int, h: float, origin: wp.vec2i):
    incoming = wp.int32(0)
    outgoing = wp.int32(0)
    c = wp.float32(0.0)
    c_loaded = wp.int32(0)
    for x in range(wp.max(0, i - 1), wp.min(i + 2, s.height.shape[1])):
        for y in range(wp.max(0, j - 1), wp.min(j + 2, s.height.shape[2])):
            hn = s.height[w, x, y]
            delta = hn - h
            diagonal = x != i and y != j
            excess = wp.abs(delta) - s.rise * (_DIAGONAL if diagonal else 1.0)
            if excess > 0.0:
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


class Avalanche:
    def __init__(self, count, dx, dt, device, soil=SAND, bounds=None):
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
        s.clock, s.dirty_ceiling = self.clock, self._dirty_ceiling
        s.surface = wp.empty((count, n, n), dtype=wp.vec2, device=self.device)
        self.ceiling = wp.full((count, side, side), wp.inf, dtype=float, device=self.device)
        s.ceiling = self.ceiling
        s.has_ceiling = wp.zeros(count, dtype=int, device=self.device)
        s.window_max = wp.full(count, value=-wp.inf, dtype=float, device=self.device)
        strips = math.ceil(n / _BLOCK) * n
        s.strips = wp.empty((count, strips), dtype=wp.vec3i, device=self.device)
        s.strip_count = wp.zeros(count, dtype=int, device=self.device)
        s.lo, s.hi, s.dx = wp.vec3(*lo), wp.vec3(*hi), dx
        s.rise = dx * (soil.friction + soil.cohesion / (soil.density * 9.81 * _SLIP_DEPTH))
        s.rate = min(1 / 8, _DIFFUSIVITY * self.period * dt / (2 * dx**2)) * _UNITS
        self.change = None
        cuda = self.device.is_cuda
        self._steel_lanes = min(4096, max(512, 8192 // count)) if cuda else 1
        self._prep_lanes = 256 if cuda else 1

    def apply(self, height, compaction, pose=None, steel=None):
        self.tick()
        if pose is not None:
            self.steel(height, pose, steel)
        self.relax(height, compaction, pose)

    def _launch(self, kernel, shape, *args):
        wp.launch(kernel, shape, [self._slope, *args], device=self.device)

    def tick(self):
        self._launch(_tick, self.clock.shape, self.period)

    def steel(self, height, pose, steel):
        """Hold back the soil under the bucket's steel."""
        count, lanes = len(self.clock), self._steel_lanes
        self._slope.height, self._slope.busy = height, self.busy
        self._launch(_prep_ceiling, (count, self._prep_lanes), pose, self._prep_lanes)
        self._launch(_steel, (count, lanes), pose, steel, lanes)

    def relax(self, height, compaction, pose=None):
        """Let slopes above repose run."""
        count, n, _ = height.shape
        self._slope.height, self._slope.compaction = height, compaction
        active = self._dummy_pose if pose is None else pose
        inputs = [self._slope, active, int(pose is not None), self.change]
        if self.device.is_cuda:
            shape = {"dim": count, "block_dim": _LANES, "device": self.device}
            wp.launch_tiled(_relax_cuda, inputs=inputs, **shape)
        else:
            self._launch(_relax_cpu, (count, n), active)
            self._launch(_commit, count, *inputs[2:])

    def reset(self, mask=None):
        if mask is None:
            self._dirty_ceiling.fill_(1)
            self.clock.zero_()
            return
        if not isinstance(mask, np.ndarray) or mask.shape != self.clock.shape or mask.dtype != bool:
            raise ValueError("Expected one boolean per world")
        selected = wp.array(mask, dtype=wp.bool, device=self.device)
        self._launch(_reset, self.clock.shape, selected)
