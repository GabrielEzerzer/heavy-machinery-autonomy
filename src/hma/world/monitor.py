"""Accumulate settled hydraulic and support measurements between live world resets."""

from typing import Any

import numpy as np
import warp as wp

from hma.machine.collision import link_triangles
from hma.world.gpu_hydraulic import AUXILIARY, EFFICIENCY, INLET, LIMIT, MAX_FLOW, RELIEF, F, Sample

wp.set_module_options({"enable_backward": False, "max_unroll": 1})

_MASS = 1 << 28
_ENERGY = 1 << 27
_WORK = 1 << 26


def check_balance(flags):
    for bit, name in (
        (_MASS, "soil mass"),
        (_WORK, "actuator work"),
        (_ENERGY, "hydraulic energy"),
    ):
        worlds = np.flatnonzero(flags & bit)
        if worlds.size:
            raise RuntimeError(f"Invalid substep {name} balance in worlds {worlds}. Discard run.")


@wp.struct
class _Totals:
    shaft_j: F
    positive_work_j: F
    peak_resistance_n: F
    residual_j: F
    max_step_residual_fraction: F
    max_power_w: F
    max_pressure_pa: F
    volume_error: F
    sin_half_tilt_sq: F
    steps: int
    unsupported: int
    longest: int


@wp.kernel
def _reset(key: wp.array[int], totals: wp.array[_Totals]):
    w = wp.tid()
    if key[w] >= 0:
        totals[w] = _Totals()


@wp.kernel
def _observe(
    dt: F,
    power: F,
    q: wp.array2d[Any],
    before: wp.array2d[Any],
    force: wp.array2d[Any],
    resistance: wp.array[float],
    loads: wp.array2d[float],
    oil: wp.array[Sample],
    totals: wp.array[_Totals],
    overflow: wp.array[int],
):
    w = wp.tid()
    s = oil[w]
    t = totals[w]
    work = F(0.0)
    for j in range(14):
        delta = F(q[w, 7 + j]) - F(before[w, 7 + j])
        motor = F(force[w, 6 + j]) * delta
        work += motor
        t.positive_work_j += wp.max(motor, F(0.0))
    if not wp.isfinite(work) or wp.abs(work - s.work) > F(1e-6):
        overflow[w] = overflow[w] | _WORK
    t.peak_resistance_n = wp.max(t.peak_resistance_n, F(resistance[w]))
    t.shaft_j += s.shaft * dt
    t.residual_j += s.residual
    if s.shaft > F(0.0):
        error = wp.abs(s.residual) / (s.shaft * dt)
        t.max_step_residual_fraction = wp.max(t.max_step_residual_fraction, error)
    t.max_power_w = wp.max(t.max_power_w, s.shaft)
    t.volume_error += s.volume_error
    x, y = F(q[w, 4]), F(q[w, 5])
    t.sin_half_tilt_sq = wp.max(t.sin_half_tilt_sq, x * x + y * y)
    left, right = loads[w, 0], loads[w, 1]
    if F(t.steps) * dt >= F(1.0) and left == 0.0 and right == 0.0:
        t.unsupported += 1
        t.longest = wp.max(t.longest, t.unsupported)
    else:
        t.unsupported = 0
    t.steps += 1
    valid = (
        wp.isfinite(left)
        and left >= 0.0
        and wp.isfinite(right)
        and right >= 0.0
        and wp.isfinite(t.shaft_j)
        and wp.isfinite(resistance[w])
        and wp.isfinite(t.positive_work_j)
        and wp.isfinite(t.residual_j)
        and s.shaft >= AUXILIARY
        and s.shaft <= power + F(1.0e-6)
        and s.rail >= F(0.0)
        and s.rail <= RELIEF
        and wp.isfinite(s.loss)
        and s.loss >= F(0.0)
        and wp.isfinite(s.stored)
        and s.stored >= F(0.0)
        and wp.isfinite(s.work)
        and s.volume_error >= F(0.0)
        and t.volume_error <= F(1.0e-6)
        and (s.limited == F(0.0) or s.limited == F(1.0))
    )
    flow = F(0.0)
    for i in range(12):
        j = i // 2
        t.max_pressure_pa = wp.max(t.max_pressure_pa, s.pressure[i])
        flow += s.flow[i]
        valid = (
            valid
            and s.pressure[i] >= F(0.0)
            and s.pressure[i] <= LIMIT[j]
            and s.command[i] >= F(0.0)
            and s.command[i] <= LIMIT[j]
            and s.request[i] >= F(0.0)
            and s.request[i] <= INLET[j] + F(1.0e-12)
            and s.flow[i] >= F(0.0)
            and s.flow[i] <= s.request[i] + F(1.0e-12)
            and s.bypass[i] >= F(0.0)
            and s.bypass[i] <= s.flow[i]
            and wp.isfinite(s.makeup[i])
            and s.makeup[i] >= F(0.0)
            and wp.isfinite(s.return_flow[i])
            and s.return_flow[i] >= F(0.0)
            and wp.isfinite(s.relief[i])
            and s.relief[i] >= F(0.0)
        )
    expected = AUXILIARY + s.rail * flow / EFFICIENCY
    if not valid or flow > MAX_FLOW + F(1.0e-12) or wp.abs(expected - s.shaft) > F(1.0e-6):
        overflow[w] = overflow[w] | (1 << 30)
    totals[w] = t


for _dtype in (wp.float32, wp.float64):
    wp.overload(_observe, {name: wp.array2d[_dtype] for name in ("q", "before", "force")})


class Monitor:
    def __init__(self, terrain):
        self.dt = terrain.dt
        self.loads = terrain.tracks.loads
        self.resistance = terrain.resistance
        dtype = F if terrain.device.is_cpu else wp.float32
        self._before = wp.empty(
            (terrain.count, terrain.model.nq), dtype=dtype, device=terrain.device
        )
        self.totals = wp.zeros(terrain.count, dtype=_Totals, device=terrain.device)
        self.audit = None

    def reset(self, data, oil, power, key=None):
        if self.totals.device.is_cpu:
            self.totals.zero_()
            q = wp.array(data.qpos[None], dtype=F, copy=False, device="cpu")
            force = wp.array(data.qfrc_actuator[None], dtype=F, copy=False, device="cpu")
            sample = oil.reshape(1).view(Sample.numpy_dtype())
            oil = wp.array(sample, dtype=Sample, copy=False, device="cpu")
            self.flags = np.zeros(1, dtype=np.int32)
            flags = wp.array(self.flags, dtype=int, copy=False, device="cpu")
        else:
            wp.launch(_reset, len(self.totals), [key, self.totals], device=self.totals.device)
            q, force, flags = data.qpos, data.qfrc_actuator, data.overflow
        if self.audit is not None:
            self.audit.restart(oil, key)
        self._q = q
        self._oil, self._flags = oil, flags
        self._inputs = [
            F(self.dt),
            F(power),
            q,
            self._before,
            force,
            self.resistance,
            self.loads,
            oil,
            self.totals,
            flags,
        ]

    def begin(self):
        wp.copy(self._before, self._q)

    def observe(self):
        wp.launch(_observe, len(self.totals), self._inputs, device=self.totals.device)
        if self.audit is not None:
            self.audit.observe(self._oil, self._flags)
        if self.totals.device.is_cpu and self.flags[0]:
            check_balance(self.flags)
            raise RuntimeError("Invalid excavation substep. Discard run.")

    def read(self):
        """Return cumulative per-world snapshots. Pressure is the highest settled port pressure."""
        t = self.totals.numpy()
        fields = (
            "shaft_j",
            "positive_work_j",
            "peak_resistance_n",
            "residual_j",
            "max_step_residual_fraction",
            "max_power_w",
            "max_pressure_pa",
            "steps",
        )
        return {
            **{name: t[name].copy() for name in fields},
            "longest_unsupported_s": t["longest"] * self.dt,
            "peak_tilt_rad": 2 * np.arcsin(np.sqrt(np.minimum(t["sin_half_tilt_sq"], 1.0))),
        }


@wp.kernel
def _mass_cuda(h: wp.array3d[float], c: wp.array3d[float], partial: wp.array2d[F], lanes: int):
    w, lane = wp.tid()
    n = h.shape[1]
    row_group = lane // 32
    col_start = lane % 32
    row_stride = lanes // 32
    value = F(0.0)
    for i in range(row_group, n, row_stride):
        for j in range(col_start, n, 32):
            value += F(h[w, i, j]) + F(c[w, i, j])
    partial[w, lane] = value


@wp.kernel
def _mass_cpu(h: wp.array3d[float], c: wp.array3d[float], partial: wp.array2d[F]):
    w = wp.tid()
    n = h.shape[1]
    value = F(0.0)
    for i in range(n):
        for j in range(n):
            value += F(h[w, i, j]) + F(c[w, i, j])
    partial[w, 0] = value


@wp.kernel
def _audit(
    kg_per_m: F,
    dt: F,
    oil: wp.array[Sample],
    inv: wp.array2d[F],
    air: wp.array[F],
    partial: wp.array2d[F],
    ground: wp.array[F],
    initial: wp.array[F],
    stored: wp.array[F],
    flags: wp.array[int],
):
    w = wp.tid()
    g = F(0.0)
    for lane in range(partial.shape[1]):
        g += partial[w, lane]
    ground[w] = g
    s = oil[w]
    residual = (s.shaft - s.loss) * dt - s.work - (s.stored - stored[w])
    stored[w] = s.stored
    mass = (g - initial[w]) * kg_per_m + inv[w, 1] + air[w]
    ledger = inv[w, 0] - inv[w, 1] - inv[w, 2] - inv[w, 3]
    limit = wp.max(F(0.1), F(0.001) * inv[w, 0])
    if (
        not wp.isfinite(mass)
        or not wp.isfinite(ledger)
        or wp.abs(mass) > limit
        or wp.abs(ledger) > limit
    ):
        flags[w] = flags[w] | _MASS
    tolerance = F(0.02) * s.shaft * dt + F(1e-6)
    if wp.abs(residual) > tolerance or wp.abs(residual - s.residual) > F(1e-6):
        flags[w] = flags[w] | _ENERGY


@wp.kernel
def _restart(key: wp.array[int], oil: wp.array[Sample], initial: wp.array[F], stored: wp.array[F]):
    w = wp.tid()
    if key[w] >= 0:
        initial[w] = F(0.0)
        stored[w] = oil[w].stored


class Audit:
    """Reconstruct the balance at every physics step, including steps hidden by a graph."""

    def __init__(self, terrain):
        self.terrain = terrain
        self._is_cuda = terrain.device.is_cuda
        self._lanes = 512 if self._is_cuda else 1
        self._partial = wp.empty((terrain.count, self._lanes), dtype=F, device=terrain.device)
        self.ground = wp.empty(terrain.count, dtype=F, device=terrain.device)
        self.initial = wp.empty_like(self.ground)
        self.stored = wp.empty_like(self.ground)

    def restart(self, oil, key):
        if key is None:
            key = wp.zeros(1, dtype=int, device="cpu")
        wp.launch(
            _restart, len(key), [key, oil, self.initial, self.stored], device=self.terrain.device
        )

    def reset(self, height, stored):
        self.initial.assign(height.sum(axis=(1, 2), dtype=float))
        self.stored.assign(np.asarray(stored, dtype=float).reshape(-1).copy())

    def observe(self, oil, flags):
        t = self.terrain
        if self._is_cuda:
            wp.launch(
                _mass_cuda,
                (t.count, self._lanes),
                [t.height, t.compaction, self._partial, self._lanes],
                device=t.device,
            )
        else:
            wp.launch(
                _mass_cpu,
                t.count,
                [t.height, t.compaction, self._partial],
                device=t.device,
            )
        wp.launch(
            _audit,
            t.count,
            [
                t.tool._kg_per_m,
                F(t.dt),
                oil,
                t.tool.inventory,
                t.tool.airborne,
                self._partial,
                self.ground,
                self.initial,
                self.stored,
                flags,
            ],
            device=t.device,
        )


@wp.kernel
def _prep_part_bounds(
    dx: float,
    h: wp.array3d[float],
    pose: wp.array2d[wp.transform],
    lo: wp.array[wp.vec3],
    hi: wp.array[wp.vec3],
    min_z: wp.array2d[float],
    box: wp.array3d[int],
    upper: wp.array2d[float],
):
    w, p_idx = wp.tid()
    tf = pose[w, p_idx + 1]
    l = lo[p_idx]
    u = hi[p_idx]
    n = h.shape[1]
    half = 0.5 * float(n - 1)
    mz = wp.float32(wp.inf)
    xlo = wp.float32(wp.inf)
    xhi = wp.float32(-wp.inf)
    ylo = wp.float32(wp.inf)
    yhi = wp.float32(-wp.inf)
    for c in range(8):
        pt = wp.vec3(
            l[0] if (c & 1) == 0 else u[0],
            l[1] if (c & 2) == 0 else u[1],
            l[2] if (c & 4) == 0 else u[2],
        )
        q = wp.transform_point(tf, pt)
        mz = wp.min(mz, q[2])
        xlo = wp.min(xlo, q[0])
        xhi = wp.max(xhi, q[0])
        ylo = wp.min(ylo, q[1])
        yhi = wp.max(yhi, q[1])
    min_z[w, p_idx] = mz
    max_lo = wp.max(0, n - 2)
    min_hi = wp.min(1, n - 1)
    i0 = wp.clamp(int(wp.floor(xlo / dx + half)), 0, max_lo)
    i1 = wp.clamp(int(wp.ceil(xhi / dx + half)) + 1, min_hi, n - 1)
    j0 = wp.clamp(int(wp.floor(ylo / dx + half)), 0, max_lo)
    j1 = wp.clamp(int(wp.ceil(yhi / dx + half)) + 1, min_hi, n - 1)
    box[w, p_idx, 0] = i0
    box[w, p_idx, 1] = i1
    box[w, p_idx, 2] = j0
    box[w, p_idx, 3] = j1
    upper[w, p_idx] = -wp.inf


@wp.kernel
def _scan_part_upper(
    h: wp.array3d[float],
    box: wp.array3d[int],
    upper: wp.array2d[float],
    lanes: int,
):
    w, p_idx, lane = wp.tid()
    i0 = box[w, p_idx, 0]
    i1 = box[w, p_idx, 1]
    j0 = box[w, p_idx, 2]
    j1 = box[w, p_idx, 3]
    rows = i1 - i0 + 1
    cols = j1 - j0 + 1
    total = rows * cols
    top = wp.float32(-wp.inf)
    for k in range(lane, total, lanes):
        i = i0 + k // cols
        j = j0 + k % cols
        top = wp.max(top, h[w, i, j])
    if top > upper[w, p_idx]:
        wp.atomic_max(upper, w, p_idx, top)


@wp.kernel
def _overlap(
    dx: float,
    h: wp.array3d[float],
    pose: wp.array2d[wp.transform],
    points: wp.array[wp.vec3],
    offsets: wp.array[int],
    runners: int,
    min_z: wp.array2d[float],
    upper: wp.array2d[float],
    peak: wp.array2d[float],
    guard: wp.array[int],
    lanes: int,
):
    w, lane = wp.tid()
    n = h.shape[1]
    half = 0.5 * float(n - 1)
    max_idx = float(n - 1)
    for p_idx in range(4):
        top = upper[w, p_idx]
        if min_z[w, p_idx] - 1.0e-5 >= top:
            continue
        part = p_idx + 1
        tf = pose[w, part]
        start = offsets[p_idx]
        end = offsets[p_idx + 1]
        best_r = wp.float32(0.0)
        best_w = wp.float32(0.0)
        hit_g = wp.int32(0)
        for k in range(start + lane, end, lanes):
            p = wp.transform_point(tf, points[k])
            if p[2] >= top:
                continue
            x = wp.clamp(p[0] / dx + half, 0.0, max_idx)
            y = wp.clamp(p[1] / dx + half, 0.0, max_idx)
            if k < runners:
                nearest = h[w, int(x + 0.5), int(y + 0.5)]
                if nearest > p[2]:
                    best_r = wp.max(best_r, nearest - p[2])
            i, j = wp.min(int(x), n - 2), wp.min(int(y), n - 2)
            a = wp.lerp(h[w, i, j], h[w, i + 1, j], x - float(i))
            b = wp.lerp(h[w, i, j + 1], h[w, i + 1, j + 1], x - float(i))
            depth = wp.lerp(a, b, y - float(j)) - p[2]
            if depth > 0.0:
                if part == 1:
                    best_w = wp.max(best_w, depth)
                else:
                    hit_g = 1
        if best_r > peak[w, 0]:
            wp.atomic_max(peak, w, 0, best_r)
        if best_w > peak[w, 1]:
            wp.atomic_max(peak, w, 1, best_w)
        if hit_g != 0:
            wp.atomic_or(guard, w, 1 << (part - 2))


def _surface(faces, spacing):
    """Sample each triangle along its shortest edge and from there to the opposite vertex."""
    lengths = np.linalg.norm(np.roll(faces, -1, axis=1) - faces, axis=2)
    order = (lengths.argmin(axis=1)[:, None] + np.arange(3)) % 3
    a, b, c = np.take_along_axis(faces, order[:, :, None], axis=1).transpose(1, 0, 2)
    u = np.maximum(1, np.ceil(lengths.min(axis=1) / spacing).astype(int))
    v = np.maximum(1, np.ceil(lengths.max(axis=1) / spacing).astype(int))
    counts = (u + 1) * (v + 1)
    face = np.repeat(np.arange(len(counts)), counts)
    index = np.arange(len(face)) - np.repeat(counts.cumsum() - counts, counts)
    i, j = np.divmod(index, v[face] + 1)
    edge = a[face] + (i / u[face])[:, None] * (b[face] - a[face])
    return edge + (j / v[face])[:, None] * (c[face] - edge)


def _house(geom, spacing):
    axes = [np.linspace(-s, s, 1 + int(np.ceil(2 * s / spacing))) for s in geom.size]
    surfaces = []
    for axis in range(3):
        sides = axes.copy()
        sides[axis] = sides[axis][[0, -1]] if axis != 2 else sides[axis][:1]
        surfaces.append(np.stack(np.meshgrid(*sides), axis=-1).reshape(-1, 3))
    return geom.pos + np.vstack(surfaces)


def _unique_f32(points):
    return np.unique(np.asarray(points, dtype=np.float32), axis=0)


class ContactScreen:
    """Screen bucket faces and unsupported links against the bed before each soil update."""

    def __init__(self, terrain):
        from hma.world.shell import _triangles

        dx = terrain.dx
        runners, walls = (
            _unique_f32(_surface(np.vstack(list(_triangles(terrain.model, parts))), dx * 0.5))
            for parts in (("runner",), ("shell", "cheek"))
        )
        groups = [
            np.vstack((runners, walls)),
            _unique_f32(_surface(link_triangles("arm"), dx)),
            _unique_f32(_surface(link_triangles("boom"), dx)),
            _unique_f32(_house(terrain.model.geom("house_guard"), dx)),
        ]
        offsets = np.zeros(5, dtype=np.int32)
        offsets[1:] = np.cumsum([len(g) for g in groups])
        lo = np.stack([g.min(axis=0) for g in groups])
        hi = np.stack([g.max(axis=0) for g in groups])
        dev = terrain.device
        self.peak = wp.zeros((terrain.count, 2), dtype=float, device=dev)
        self.guard = wp.zeros(terrain.count, dtype=int, device=dev)
        self._count = terrain.count
        self._dx = dx
        self._height = terrain.height
        self._pose = terrain.pose
        self._lo = wp.array(lo, dtype=wp.vec3, device=dev)
        self._hi = wp.array(hi, dtype=wp.vec3, device=dev)
        self._min_z = wp.empty((terrain.count, 4), dtype=float, device=dev)
        self._box = wp.empty((terrain.count, 4, 4), dtype=int, device=dev)
        self._upper = wp.empty((terrain.count, 4), dtype=float, device=dev)
        self._points = wp.array(np.vstack(groups), dtype=wp.vec3, device=dev)
        self._offsets = wp.array(offsets, dtype=int, device=dev)
        self._runners = len(runners)
        self._scan_lanes = 64 if dev.is_cuda else 1
        self._overlap_lanes = min(4096, max(256, 8192 // terrain.count)) if dev.is_cuda else 1
        self._shape = (terrain.count, int(offsets[-1]))

    def observe(self):
        dev = self.peak.device
        wp.launch(
            _prep_part_bounds,
            (self._count, 4),
            [
                self._dx,
                self._height,
                self._pose,
                self._lo,
                self._hi,
                self._min_z,
                self._box,
                self._upper,
            ],
            device=dev,
        )
        wp.launch(
            _scan_part_upper,
            (self._count, 4, self._scan_lanes),
            [self._height, self._box, self._upper, self._scan_lanes],
            device=dev,
        )
        wp.launch(
            _overlap,
            (self._count, self._overlap_lanes),
            [
                self._dx,
                self._height,
                self._pose,
                self._points,
                self._offsets,
                self._runners,
                self._min_z,
                self._upper,
                self.peak,
                self.guard,
                self._overlap_lanes,
            ],
            device=dev,
        )

    def check(self):
        flags = self.guard.numpy()
        for i, part in enumerate(("arm", "boom", "upper")):
            worlds = np.flatnonzero(flags & (1 << i))
            if worlds.size:
                raise RuntimeError(
                    f"Invalid unsupported soil contact on {part} in worlds {worlds}. Discard run."
                )
