"""Accumulate settled hydraulic and support measurements between live world resets."""

from typing import Any

import numpy as np
import warp as wp

from hma.world.gpu_hydraulic import AUXILIARY, EFFICIENCY, INLET, LIMIT, MAX_FLOW, RELIEF, F, Sample

wp.set_module_options({"enable_backward": False, "max_unroll": 1})

_MASS = 1 << 28
_ENERGY = 1 << 27


def check_balance(flags):
    for bit, name in ((_MASS, "soil mass"), (_ENERGY, "hydraulic energy")):
        worlds = np.flatnonzero(flags & bit)
        if worlds.size:
            raise RuntimeError(f"Invalid substep {name} balance in worlds {worlds}. Discard run.")


@wp.struct
class _Totals:
    shaft_j: F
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
    loads: wp.array2d[float],
    oil: wp.array[Sample],
    totals: wp.array[_Totals],
    overflow: wp.array[int],
):
    w = wp.tid()
    s = oil[w]
    t = totals[w]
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


wp.overload(_observe, {"q": wp.array2d[wp.float32]})
wp.overload(_observe, {"q": wp.array2d[wp.float64]})


class Monitor:
    def __init__(self, terrain):
        self.dt = terrain.dt
        self.loads = terrain.tracks.loads
        self.totals = wp.zeros(terrain.count, dtype=_Totals, device=terrain.device)
        self.audit = None

    def reset(self, data, oil, power, key=None):
        if self.totals.device.is_cpu:
            self.totals.zero_()
            q = wp.array(data.qpos[None], dtype=F, copy=False, device="cpu")
            sample = oil.reshape(1).view(Sample.numpy_dtype())
            oil = wp.array(sample, dtype=Sample, copy=False, device="cpu")
            self.flags = np.zeros(1, dtype=np.int32)
            flags = wp.array(self.flags, dtype=int, copy=False, device="cpu")
        else:
            wp.launch(_reset, len(self.totals), [key, self.totals], device=self.totals.device)
            q, flags = data.qpos, data.overflow
        self._oil, self._flags = oil, flags
        self._inputs = [F(self.dt), F(power), q, self.loads, oil, self.totals, flags]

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
def _mass(h: wp.array3d[float], c: wp.array3d[float], total: wp.array[F]):
    w, lane = wp.tid()
    n = h.shape[1]
    value = F(0.0)
    for k in range(lane, n * n, 2048):
        i, j = k // n, k % n
        value += F(h[w, i, j]) + F(c[w, i, j])
    wp.atomic_add(total, w, value)


@wp.kernel
def _audit(
    kg_per_m: F,
    dt: F,
    oil: wp.array[Sample],
    inv: wp.array2d[F],
    air: wp.array[F],
    ground: wp.array[F],
    initial: wp.array[F],
    stored: wp.array[F],
    flags: wp.array[int],
):
    w = wp.tid()
    s = oil[w]
    residual = (s.shaft - s.loss) * dt - s.work - (s.stored - stored[w])
    stored[w] = s.stored
    mass = (ground[w] - initial[w]) * kg_per_m + inv[w, 1] + air[w]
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


class Audit:
    """Reconstruct the balance at every physics step, including steps hidden by a graph."""

    def __init__(self, terrain):
        self.terrain = terrain
        self.ground = wp.empty(terrain.count, dtype=F, device=terrain.device)
        self.initial = wp.empty_like(self.ground)
        self.stored = wp.empty_like(self.ground)

    def reset(self, height, stored):
        self.initial.assign(height.sum(axis=(1, 2), dtype=float))
        self.stored.assign(np.asarray(stored, dtype=float).reshape(-1).copy())

    def observe(self, oil, flags):
        t = self.terrain
        self.ground.zero_()
        wp.launch(_mass, (t.count, 2048), [t.height, t.compaction, self.ground], device=t.device)
        wp.launch(
            _audit,
            t.count,
            [
                t.tool._kg_per_m,
                F(t.dt),
                oil,
                t.tool.inventory,
                t.tool.airborne,
                self.ground,
                self.initial,
                self.stored,
                flags,
            ],
            device=t.device,
        )


@wp.kernel
def _overlap(
    dx: float,
    h: wp.array3d[float],
    pose: wp.array2d[wp.transform],
    points: wp.array[wp.vec3],
    runners: int,
    peak: wp.array2d[float],
):
    w, k = wp.tid()
    p = wp.transform_point(pose[w, 1], points[k])
    n = h.shape[1]
    x = wp.clamp((p[0] + 10.0) / dx - 0.5, 0.0, float(n - 1))
    y = wp.clamp((p[1] + 10.0) / dx - 0.5, 0.0, float(n - 1))
    if k < runners:
        nearest = h[w, int(x + 0.5), int(y + 0.5)]
        wp.atomic_max(peak, w, 0, nearest - p[2])
    i, j = wp.min(int(x), n - 2), wp.min(int(y), n - 2)
    a = wp.lerp(h[w, i, j], h[w, i + 1, j], x - float(i))
    b = wp.lerp(h[w, i, j + 1], h[w, i + 1, j + 1], x - float(i))
    wp.atomic_max(peak, w, 1, wp.lerp(a, b, y - float(j)) - p[2])


class ContactScreen:
    """Compare actual runner, cheek and shell vertices with the bed at decision boundaries."""

    def __init__(self, terrain):
        from hma.world.shell import _triangles

        self.terrain = terrain
        runners, walls = (
            np.unique(np.vstack(list(_triangles(terrain.model, parts))).reshape(-1, 3), axis=0)
            for parts in (("runner",), ("shell", "cheek"))
        )
        self.count = len(runners)
        self.points = wp.array(np.vstack((runners, walls)), dtype=wp.vec3, device=terrain.device)
        self.peak = wp.zeros((terrain.count, 2), dtype=float, device=terrain.device)

    def observe(self):
        t = self.terrain
        wp.launch(
            _overlap,
            (t.count, len(self.points)),
            [t.dx, t.height, t.pose, self.points, self.count, self.peak],
            device=t.device,
        )
