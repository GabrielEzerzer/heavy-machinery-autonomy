"""Surface soil above repose diffuses downhill with an assumed 50 mm mobile layer.
Each pair exchanges loose mass in float32 height increments for a two-metre bed.
"""

import math

import numpy as np
import warp as wp

from hma.world.cutting import _TIP, _WIDTH
from hma.world.material import SAND

wp.set_module_options({"enable_backward": False})

_SLIP_DEPTH = 0.5
_DIFFUSIVITY = math.sqrt(9.81 * 0.05**3)
_UNITS = 2.0**23
_DIAGONAL = math.sqrt(2)
_REACH = 2.0
_BLOCK = 16


@wp.func
def _window_start(pose: wp.transform, dx: float, h_rows: int, h_cols: int, side: int):
    p = wp.transform_get_translation(pose)
    return wp.vec2i(
        int(wp.floor(p[0] / dx + 0.5 * float(h_rows))) - side // 2,
        int(wp.floor(p[1] / dx + 0.5 * float(h_cols))) - side // 2,
    )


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
def _tick(
    clock: wp.array(dtype=int),
    period: int,
    has_ceiling: wp.array(dtype=int),
    window_max: wp.array(dtype=float),
    dirty_count: wp.array(dtype=int),
):
    w = wp.tid()
    c = (clock[w] + 1) % period
    clock[w] = c
    if c == 0:
        has_ceiling[w] = 0
        window_max[w] = -wp.inf
        dirty_count[w] = 0


@wp.kernel
def _reset(
    clock: wp.array(dtype=int), dirty_ceiling: wp.array(dtype=int), mask: wp.array(dtype=wp.bool)
):
    w = wp.tid()
    if mask[w]:
        clock[w] = 0
        dirty_ceiling[w] = 1


@wp.kernel
def _prep_ceiling(
    clock: wp.array(dtype=int),
    height: wp.array3d(dtype=float),
    ceiling: wp.array3d(dtype=float),
    pose: wp.array2d(dtype=wp.transform),
    lo: wp.vec3,
    hi: wp.vec3,
    dx: float,
    dirty_ceiling: wp.array(dtype=int),
    window_max: wp.array(dtype=float),
    busy: wp.array(dtype=int),
    lanes: int,
):
    w, lane = wp.tid()
    if clock[w] != 0 or busy[w] == 0:
        return
    side = ceiling.shape[1]
    if dirty_ceiling[w] != 0:
        for k in range(lane, side * side, lanes):
            ceiling[w, k // side, k % side] = wp.inf
    h_rows = height.shape[1]
    h_cols = height.shape[2]
    wlo, whi = _aabb_world(pose[w, 1], lo, hi)
    i0 = wp.clamp(int(wp.floor(wlo[0] / dx + 0.5 * float(h_rows))) - 2, 0, h_rows - 1)
    i1 = wp.clamp(int(wp.floor(whi[0] / dx + 0.5 * float(h_rows))) + 2, 0, h_rows - 1)
    j0 = wp.clamp(int(wp.floor(wlo[1] / dx + 0.5 * float(h_cols))) - 2, 0, h_cols - 1)
    j1 = wp.clamp(int(wp.floor(whi[1] / dx + 0.5 * float(h_cols))) + 2, 0, h_cols - 1)
    rows = i1 - i0 + 1
    cols = j1 - j0 + 1
    top = wp.float32(-wp.inf)
    for k in range(lane, rows * cols, lanes):
        i = i0 + k // cols
        j = j0 + k % cols
        top = wp.max(top, height[w, i, j])
    if top > window_max[w]:
        wp.atomic_max(window_max, w, top)


@wp.kernel
def _steel(
    clock: wp.array(dtype=int),
    ceiling: wp.array3d(dtype=float),
    pose: wp.array2d(dtype=wp.transform),
    points: wp.array(dtype=wp.vec3),
    lo: wp.vec3,
    hi: wp.vec3,
    dx: float,
    h_rows: int,
    h_cols: int,
    window_max: wp.array(dtype=float),
    has_ceiling: wp.array(dtype=int),
    lanes: int,
):
    w, lane = wp.tid()
    if clock[w] != 0:
        return
    bucket = pose[w, 1]
    top = window_max[w]
    wlo, _ = _aabb_world(bucket, lo, hi)
    if wlo[2] - 1.0e-5 > top:
        return
    side = ceiling.shape[1]
    origin = _window_start(bucket, dx, h_rows, h_cols, side)
    rows = int(wp.ceil(0.4 / dx))
    cols = int(wp.ceil(2.0 * _WIDTH / dx))
    total = points.shape[0] + (rows + 1) * (cols + 1)
    hit = wp.int32(0)
    for k in range(lane, total, lanes):
        point = wp.vec3()
        if k < points.shape[0]:
            point = points[k]
        else:
            index = k - points.shape[0]
            t = float(index // (cols + 1)) / float(rows)
            y = _WIDTH * (float(index % (cols + 1)) / float(cols) - 0.5)
            point = _TIP + wp.vec3(-0.134 * t, y, -0.124 * t)
        p = wp.transform_point(pose[w, 1], point)
        i = int(wp.floor(p[0] / dx + 0.5 * float(h_rows)))
        j = int(wp.floor(p[1] / dx + 0.5 * float(h_cols)))
        if i >= 0 and j >= 0 and i < h_rows and j < h_cols:
            u = i - origin[0]
            v = j - origin[1]
            if p[2] <= top and u >= 0 and u < side and v >= 0 and v < side:
                hit = 1
                if p[2] < ceiling[w, u, v]:
                    wp.atomic_min(ceiling, w, u, v, p[2])
    if hit != 0:
        has_ceiling[w] = 1


@wp.func
def _negative_zero(h: float):
    return h == 0.0 and 1.0 / h < 0.0


@wp.struct
class _Slope:
    clock: wp.array(dtype=int)
    height: wp.array3d(dtype=float)
    compaction: wp.array3d(dtype=float)
    surface: wp.array3d(dtype=wp.vec2)
    ceiling: wp.array3d(dtype=float)
    has_ceiling: wp.array(dtype=int)
    strips: wp.array2d(dtype=wp.vec3i)
    strip_count: wp.array(dtype=int)
    dx: float
    rise: float
    rate: float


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
    n, m = s.height.shape[1], s.height.shape[2]
    return _window_start(pose[w, 1], s.dx, n, m, s.ceiling.shape[1])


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


@wp.kernel
def _relax_cuda(s: _Slope, pose: wp.array2d(dtype=wp.transform)):
    w, strip, j = wp.tid()
    if s.clock[w] != 0:
        return
    n = s.height.shape[1]
    i0 = strip * _BLOCK
    before = wp.max(0, i0 - 1)
    jm = wp.max(0, j - 1)
    jp = wp.min(s.height.shape[2] - 1, j + 1)
    a0 = s.height[w, before, jm]
    b0 = s.height[w, before, j]
    c0 = s.height[w, before, jp]
    a1 = s.height[w, i0, jm]
    b1 = s.height[w, i0, j]
    c1 = s.height[w, i0, jp]
    origin = _window(s, pose, w)
    bits = wp.int32(0)
    for i in range(i0, wp.min(i0 + _BLOCK, n)):
        after = wp.min(n - 1, i + 1)
        a2 = s.height[w, after, jm]
        b2 = s.height[w, after, j]
        c2 = s.height[w, after, jp]
        lo = wp.min(wp.min(wp.min(a0, b0), wp.min(c0, a1)), wp.min(wp.min(c1, a2), wp.min(b2, c2)))
        hi = wp.max(wp.max(wp.max(a0, b0), wp.max(c0, a1)), wp.max(wp.max(c1, a2), wp.max(b2, c2)))
        if hi - b1 > s.rise or b1 - lo > s.rise or _negative_zero(b1):
            bits |= _settle(s, w, i, j, b1, origin) << (i - i0)
        a0, b0, c0 = a1, b1, c1
        a1, b1, c1 = a2, b2, c2
    _mark(s, w, i0, j, bits)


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
            lo = wp.min(
                wp.min(wp.min(a0, b0), wp.min(c0, a1)), wp.min(wp.min(c1, a2), wp.min(b2, c2))
            )
            hi = wp.max(
                wp.max(wp.max(a0, b0), wp.max(c0, a1)), wp.max(wp.max(c1, a2), wp.max(b2, c2))
            )
            if hi - b1 > s.rise or b1 - lo > s.rise or _negative_zero(b1):
                bits |= _settle(s, w, i, j, b1, origin) << (j - j0)
            a0, b0, c0 = a1, b1, c1
            a1, b1, c1 = a2, b2, c2
        _mark(s, w, i, j0, bits)


@wp.kernel
def _commit(
    s: _Slope,
    step: wp.vec2i,
    dirty_ceiling: wp.array(dtype=int),
    with_pose: int,
    lanes: int,
    bed_change: wp.array(dtype=wp.float64),
):
    w, lane = wp.tid()
    if s.clock[w] != 0:
        return
    if lane == 0 and with_pose != 0:
        dirty_ceiling[w] = s.has_ceiling[w]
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


class Avalanche:
    def __init__(self, count, dx, dt, device, soil=SAND, bounds=None):
        self.device = wp.get_device(device)
        self.clock = wp.zeros(count, dtype=int, device=self.device)
        n = round(20 / dx)
        lo, hi = ([-_REACH] * 3, [_REACH] * 3) if bounds is None else bounds
        lip = np.array(_TIP) + [[-0.134, -0.5 * _WIDTH, -0.124], [0, 0.5 * _WIDTH, 0]]
        lo, hi = np.minimum(lo, lip[0]), np.maximum(hi, lip[1])
        self._lo, self._hi = wp.vec3(*lo), wp.vec3(*hi)
        reach = np.linalg.norm(np.maximum(np.abs(lo), np.abs(hi)))
        side = min(n, 2 * math.ceil(reach / dx) + 5)
        self.surface = wp.empty((count, n, n), dtype=wp.vec2, device=self.device)
        self.ceiling = wp.full((count, side, side), value=wp.inf, dtype=float, device=self.device)
        self._has_ceiling = wp.zeros(count, dtype=int, device=self.device)
        self._dirty_ceiling = wp.zeros(count, dtype=int, device=self.device)
        self.busy = wp.ones(count, dtype=int, device=self.device)
        self._window_max = wp.full(count, value=-wp.inf, dtype=float, device=self.device)
        self._dummy_pose = wp.zeros((count, 2), dtype=wp.transform, device=self.device)
        nrows = (n + _BLOCK - 1) // _BLOCK
        self._dirty_strip = wp.empty((count, nrows * n), dtype=wp.vec3i, device=self.device)
        self._dirty_count = wp.zeros(count, dtype=int, device=self.device)
        self.dx = dx
        hz = 32 if dx >= 0.1 else 64 if dx >= 0.05 else 256
        self.period = max(1, round(1 / (dt * hz)))
        self.rate = min(1 / 8, _DIFFUSIVITY * self.period * dt / (2 * dx**2)) * _UNITS
        self.rise = dx * (soil.friction + soil.cohesion / (soil.density * 9.81 * _SLIP_DEPTH))
        self.change = None
        self._is_cuda = self.device.is_cuda
        self._slope = slope = _Slope()
        slope.clock, slope.surface, slope.ceiling = self.clock, self.surface, self.ceiling
        slope.has_ceiling = self._has_ceiling
        slope.strips, slope.strip_count = self._dirty_strip, self._dirty_count
        slope.dx, slope.rise, slope.rate = dx, self.rise, self.rate
        self._steel_lanes = min(4096, max(512, 8192 // count)) if self._is_cuda else 1
        self._prep_lanes = 256 if self._is_cuda else 1
        self._commit_lanes = 512 if self._is_cuda else 1

    def apply(self, height, compaction, pose=None, points=None):
        self.tick()
        if pose is not None:
            self.steel(height, pose, points)
        self.relax(height, compaction, pose)

    def tick(self):
        wp.launch(
            _tick,
            self.clock.shape,
            [self.clock, self.period, self._has_ceiling, self._window_max, self._dirty_count],
            device=self.device,
        )

    def steel(self, height, pose, points):
        """Hold back the soil under the bucket's steel."""
        count, h_rows, h_cols = height.shape
        wp.launch(
            _prep_ceiling,
            (count, self._prep_lanes),
            [
                self.clock,
                height,
                self.ceiling,
                pose,
                self._lo,
                self._hi,
                self.dx,
                self._dirty_ceiling,
                self._window_max,
                self.busy,
                self._prep_lanes,
            ],
            device=self.device,
        )
        wp.launch(
            _steel,
            (count, self._steel_lanes),
            [
                self.clock,
                self.ceiling,
                pose,
                points,
                self._lo,
                self._hi,
                self.dx,
                h_rows,
                h_cols,
                self._window_max,
                self._has_ceiling,
                self._steel_lanes,
            ],
            device=self.device,
        )

    def relax(self, height, compaction, pose=None):
        """Let slopes above repose run."""
        count, h_rows, h_cols = height.shape
        slope, cuda = self._slope, self._is_cuda
        slope.height, slope.compaction = height, compaction
        shape = (count, math.ceil(h_rows / _BLOCK), h_cols) if cuda else (count, h_rows)
        wp.launch(
            _relax_cuda if cuda else _relax_cpu,
            shape,
            [slope, self._dummy_pose if pose is None else pose],
            device=self.device,
        )
        lanes = self._commit_lanes
        step = wp.vec2i(1, 0) if cuda else wp.vec2i(0, 1)
        wp.launch(
            _commit,
            (count, lanes),
            [slope, step, self._dirty_ceiling, int(pose is not None), lanes, self.change],
            device=self.device,
        )

    def reset(self, mask=None):
        if mask is None:
            self._dirty_ceiling.fill_(1)
            self.clock.zero_()
            return
        if not isinstance(mask, np.ndarray) or mask.shape != self.clock.shape or mask.dtype != bool:
            raise ValueError("Expected one boolean per world")
        selected = wp.array(mask, dtype=wp.bool, device=self.device)
        args = [self.clock, self._dirty_ceiling, selected]
        wp.launch(_reset, self.clock.shape, args, device=self.device)
