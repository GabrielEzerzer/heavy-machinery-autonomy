"""Accumulate settled hydraulic and support measurements between live world resets."""

from typing import Any

import numpy as np
import warp as wp

from hma.machine.collision import link_triangles
from hma.world.clearance import CLEARANCE_BIT
from hma.world.column import ground
from hma.world.faults import MachineFault, UnconfirmedLimit
from hma.world.gpu_hydraulic import (
    AUXILIARY,
    BYPASS,
    COMMAND,
    EFFICIENCY,
    FLOW,
    INLET,
    LIMIT,
    LIMITED,
    LOSS,
    MAKEUP,
    MAX_FLOW,
    PRESSURE,
    RAIL,
    RELIEF,
    RELIEVED,
    REQUEST,
    RESIDUAL,
    RETURN,
    SHAFT,
    STORED,
    VOLUME,
    WORK,
    F,
    Sample,
)
from hma.world.lanes import LANES, any_lane, summed

wp.set_module_options({"enable_backward": False})

_MASS = 1 << 28
_ENERGY = 1 << 27
_WORK = 1 << 26
_BLOCK = 32
_GROUP = 8
_PART = 1024
_Soil = wp.types.vector(length=2 * _GROUP, dtype=float)
_CLEAR = 1.0e-3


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
class Totals:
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


def raise_fault(flags, terrain=None):
    """Name the first fault of a CUDA batch from its overflow flags and its terrain."""
    try:
        if (flags & CLEARANCE_BIT).any():
            raise MachineFault("Insufficient machine clearance. Discard run.")
        if terrain is not None:
            terrain.check()
    except MachineFault as error:
        if (flags & ~CLEARANCE_BIT).any():
            raise UnconfirmedLimit(str(error)) from error
        raise
    check_balance(flags)
    raise RuntimeError(f"CUDA overflow or invalid state (flags {flags}). Discard run.")


def support(totals, dt):
    """Tilt and the longest time off the ground, from the cumulative totals."""
    return {
        "longest_unsupported_s": totals["longest"] * dt,
        "peak_tilt_rad": 2 * np.arcsin(np.sqrt(np.minimum(totals["sin_half_tilt_sq"], 1.0))),
    }


@wp.kernel
def _reset(key: wp.array[int], totals: wp.array[Totals]):
    w = wp.tid()
    if key[w] >= 0:
        totals[w] = Totals()


@wp.func
def _sound(oil: wp.array2d[F], w: int, i: int):
    """Whether every measurement of a port lies within its limits."""
    limit, inlet = LIMIT[i // 2], INLET[i // 2]
    pressure, command, request = oil[w, PRESSURE + i], oil[w, COMMAND + i], oil[w, REQUEST + i]
    flow, bypass, makeup = oil[w, FLOW + i], oil[w, BYPASS + i], oil[w, MAKEUP + i]
    back, relief = oil[w, RETURN + i], oil[w, RELIEVED + i]
    return (
        pressure >= F(0.0)
        and pressure <= limit
        and command >= F(0.0)
        and command <= limit
        and request >= F(0.0)
        and request <= inlet + F(1.0e-12)
        and flow >= F(0.0)
        and flow <= request + F(1.0e-12)
        and bypass >= F(0.0)
        and bypass <= flow
        and wp.isfinite(makeup)
        and makeup >= F(0.0)
        and wp.isfinite(back)
        and back >= F(0.0)
        and wp.isfinite(relief)
        and relief >= F(0.0)
    )


@wp.kernel
def _observe(
    dt: F,
    power: F,
    q: wp.array2d[Any],
    before: wp.array2d[Any],
    force: wp.array2d[Any],
    resistance: wp.array[float],
    loads: wp.array2d[float],
    oil: wp.array2d[F],
    totals: wp.array[Totals],
    overflow: wp.array[int],
):
    w, lane = wp.tid()
    faulty = wp.bool(False)
    for i in range(lane, 12, wp.min(wp.block_dim(), LANES)):
        faulty = faulty or not _sound(oil, w, i)
    sound = not any_lane(faulty)
    if lane > 0:
        return
    rail, shaft, residual = oil[w, RAIL], oil[w, SHAFT], oil[w, RESIDUAL]
    t = totals[w]
    work = F(0.0)
    for j in range(14):
        delta = F(q[w, 7 + j]) - F(before[w, 7 + j])
        motor = F(force[w, 6 + j]) * delta
        work += motor
        t.positive_work_j += wp.max(motor, F(0.0))
    if not wp.isfinite(work) or wp.abs(work - oil[w, WORK]) > F(1e-6):
        overflow[w] = overflow[w] | _WORK
    t.peak_resistance_n = wp.max(t.peak_resistance_n, F(resistance[w]))
    t.shaft_j += shaft * dt
    t.residual_j += residual
    if shaft > F(0.0):
        error = wp.abs(residual) / (shaft * dt)
        t.max_step_residual_fraction = wp.max(t.max_step_residual_fraction, error)
    t.max_power_w = wp.max(t.max_power_w, shaft)
    t.volume_error += oil[w, VOLUME]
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
        sound
        and wp.isfinite(left)
        and left >= 0.0
        and wp.isfinite(right)
        and right >= 0.0
        and wp.isfinite(t.shaft_j)
        and wp.isfinite(resistance[w])
        and wp.isfinite(t.positive_work_j)
        and wp.isfinite(t.residual_j)
        and shaft >= AUXILIARY
        and shaft <= power + F(1.0e-6)
        and rail >= F(0.0)
        and rail <= RELIEF
        and wp.isfinite(oil[w, LOSS])
        and oil[w, LOSS] >= F(0.0)
        and wp.isfinite(oil[w, STORED])
        and oil[w, STORED] >= F(0.0)
        and wp.isfinite(oil[w, WORK])
        and oil[w, VOLUME] >= F(0.0)
        and t.volume_error <= F(1.0e-6)
        and (oil[w, LIMITED] == F(0.0) or oil[w, LIMITED] == F(1.0))
    )
    flow = F(0.0)
    for i in range(12):
        t.max_pressure_pa = wp.max(t.max_pressure_pa, oil[w, PRESSURE + i])
        flow += oil[w, FLOW + i]
    expected = AUXILIARY + rail * flow / EFFICIENCY
    if not valid or flow > MAX_FLOW + F(1.0e-12) or wp.abs(expected - shaft) > F(1.0e-6):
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
        self.totals = wp.zeros(terrain.count, dtype=Totals, device=terrain.device)
        self.audit = None

    def reset(self, data, oil, lag, power, key=None):
        if self.totals.device.is_cpu:
            self.totals.zero_()
            q = wp.array(data.qpos[None], dtype=F, copy=False, device="cpu")
            force = wp.array(data.qfrc_actuator[None], dtype=F, copy=False, device="cpu")
            sample = oil.reshape(1).view(Sample.numpy_dtype())
            oil = wp.array(sample, dtype=Sample, copy=False, device="cpu")
            lag = wp.array(lag, dtype=F, copy=False, device="cpu")
            self.flags = np.zeros(1, dtype=np.int32)
            flags = wp.array(self.flags, dtype=int, copy=False, device="cpu")
        else:
            wp.launch(_reset, len(self.totals), [key, self.totals], device=self.totals.device)
            q, force, flags = data.qpos, data.qfrc_actuator, data.overflow
        if self.audit is not None:
            self.audit.restart(oil, key)
        self._q = q
        self._oil, self._lag, self._flags = oil, lag, flags
        self._inputs = [
            F(self.dt),
            F(power),
            q,
            self._before,
            force,
            self.resistance,
            self.loads,
            oil.view(wp.types.vector(length=104, dtype=F)).view(F),
            self.totals,
            flags,
        ]

    def begin(self):
        wp.copy(self._before, self._q)

    def observe(self):
        shape = {"dim": len(self.totals), "block_dim": LANES, "device": self.totals.device}
        wp.launch_tiled(_observe, inputs=self._inputs, **shape)
        if self.audit is not None:
            self.audit.observe(self._oil, self._lag, self._flags)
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
        return {**{name: t[name].copy() for name in fields}, **support(t, self.dt)}


@wp.kernel
def _mass(h: wp.array3d[float], c: wp.array3d[float], total: wp.array[F]):
    """Add up part of a bed in the lanes of a warp, so that few additions meet at the total."""
    w, part, lane = wp.tid()
    n, lanes = h.shape[1], wp.block_dim()
    value = F(0.0)
    for start in range(part * _PART + lane, wp.min((part + 1) * _PART, n * n), lanes * _GROUP):
        soil = _Soil()
        for k in range(_GROUP):
            cell = start + k * lanes
            if cell < n * n:
                soil[2 * k] = h[w, cell // n, cell % n]
                soil[2 * k + 1] = c[w, cell // n, cell % n]
        for k in range(_GROUP):
            value += F(soil[2 * k]) + F(soil[2 * k + 1])
    value = summed(value)
    if lane == 0:
        wp.atomic_add(total, w, value)


@wp.func
def _balance(moved: F, inv: wp.array2d[F], air: wp.array[F], w: int):
    """The fault flag of a world whose bed, bucket, spill and airborne soil do not add up."""
    mass = moved + inv[w, 1] + air[w]
    ledger = inv[w, 0] - inv[w, 1] - inv[w, 2] - inv[w, 3]
    limit = wp.max(F(0.1), F(0.001) * inv[w, 0])
    if (
        not wp.isfinite(mass)
        or not wp.isfinite(ledger)
        or wp.abs(mass) > limit
        or wp.abs(ledger) > limit
    ):
        return _MASS
    return 0


@wp.kernel
def _weigh(
    kg_per_m: F,
    inv: wp.array2d[F],
    air: wp.array[F],
    ground: wp.array[F],
    initial: wp.array[F],
    change: wp.array[F],
    flags: wp.array[int],
):
    w = wp.tid()
    change[w] = ground[w] - initial[w]
    flags[w] = flags[w] | _balance(change[w] * kg_per_m, inv, air, w)


@wp.kernel
def _audit(
    kg_per_m: F,
    dt: F,
    oil: wp.array[Sample],
    lag: wp.array[F],
    inv: wp.array2d[F],
    air: wp.array[F],
    change: wp.array[F],
    stored: wp.array[F],
    flags: wp.array[int],
):
    w = wp.tid()
    s = oil[w]
    residual = (s.shaft - s.loss) * dt - s.work - (s.stored - stored[w])
    stored[w] = s.stored
    flags[w] = flags[w] | _balance(change[w] * kg_per_m, inv, air, w)
    tolerance = F(0.02) * s.shaft * dt + F(1e-6)
    if not wp.abs(residual + lag[w]) <= tolerance or wp.abs(residual - s.residual) > F(1e-6):
        flags[w] = flags[w] | _ENERGY


@wp.kernel
def _restart(
    key: wp.array[int],
    oil: wp.array[Sample],
    initial: wp.array[F],
    change: wp.array[F],
    stored: wp.array[F],
):
    w = wp.tid()
    if key[w] >= 0:
        initial[w] = F(0.0)
        change[w] = F(0.0)
        stored[w] = oil[w].stored


class Audit:
    """Reconstruct the balance at every physics step, including steps hidden by a graph.

    Every kernel that writes to the bed adds what it changed, which is all a step weighs on CUDA.
    end weighs the whole bed after the last step of a launch, so soil that changed in any other way
    and is still wrong is caught there. On the CPU every step weighs the whole bed.
    """

    def __init__(self, terrain, whole=None):
        self.terrain = terrain
        self.whole = terrain.device.is_cpu if whole is None else whole
        self.ground = wp.empty(terrain.count, dtype=F, device=terrain.device)
        self.initial = wp.empty_like(self.ground)
        self.stored = wp.empty_like(self.ground)
        self.change = wp.zeros_like(self.ground)
        for writer in (terrain.tracks, terrain.tool, terrain.shell, terrain.slopes):
            writer.change = self.change

    def restart(self, oil, key):
        if key is None:
            key = wp.zeros(1, dtype=int, device="cpu")
        args = [key, oil, self.initial, self.change, self.stored]
        wp.launch(_restart, len(key), args, device=self.terrain.device)

    def reset(self, height, stored):
        self.initial.assign(height.sum(axis=(1, 2), dtype=float))
        self.change.zero_()
        self.stored.assign(np.asarray(stored, dtype=float).reshape(-1).copy())

    def observe(self, oil, lag, flags):
        t = self.terrain
        if self.whole:
            self.end(flags)
        soil = [t.tool.inventory, t.tool.airborne, self.change]
        args = [t.tool._kg_per_m, F(t.dt), oil, lag, *soil, self.stored, flags]
        wp.launch(_audit, t.count, args, device=t.device)

    def end(self, flags):
        """Weigh the whole bed and correct the sum that the steps carry on from."""
        t = self.terrain
        self.ground.zero_()
        parts = -(-(t.height.shape[1] ** 2) // _PART)
        shape = {"dim": (t.count, parts), "block_dim": LANES, "device": t.device}
        wp.launch_tiled(_mass, inputs=[t.height, t.compaction, self.ground], **shape)
        soil = [t.tool.inventory, t.tool.airborne, self.ground, self.initial, self.change]
        wp.launch(_weigh, t.count, [t.tool._kg_per_m, *soil, flags], device=t.device)


@wp.func
def _reached(
    h: wp.array3d[float],
    pose: wp.transform,
    c: wp.vec3,
    e: wp.vec3,
    dx: float,
    known: float,
    uneven: float,
    w: int,
):
    """Whether any soil a sample in the box can read may stand deeper in the box than is known."""
    turn = wp.quat_to_matrix(wp.transform_get_rotation(pose))
    p = wp.transform_point(pose, c)
    reach = wp.vec3(
        wp.dot(wp.abs(turn[0]), e) + _CLEAR,
        wp.dot(wp.abs(turn[1]), e) + _CLEAR,
        wp.dot(wp.abs(turn[2]), e) + _CLEAR,
    )
    n = h.shape[1]
    edge = float(n - 1)
    x, y = p[0] / dx + 0.5 * edge, p[1] / dx + 0.5 * edge
    top = wp.min(int(wp.clamp(x - reach[0] / dx, 0.0, edge)), n - 2)
    left = wp.min(int(wp.clamp(y - reach[1] / dx, 0.0, edge)), n - 2)
    bottom = wp.min(int(wp.clamp(x + reach[0] / dx, 0.0, edge)), n - 2) + 1
    right = wp.min(int(wp.clamp(y + reach[1] / dx, 0.0, edge)), n - 2) + 1
    low = p[2] - reach[2] + known - uneven
    width = right + 1 - left
    cells = width * (bottom + 1 - top)
    for start in range(0, cells, _GROUP):
        clear = wp.int32(0)
        for j in range(_GROUP):
            k = wp.min(start + j, cells - 1)
            clear += wp.where(h[w, top + k // width, left + k % width] <= low, 1, 0)
        if clear < _GROUP:
            return True
    return False


@wp.kernel
def _overlap(
    dx: float,
    h: wp.array3d[float],
    pose: wp.array2d[wp.transform],
    points: wp.array[wp.vec3],
    first: wp.array[int],
    centre: wp.array[wp.vec3],
    half: wp.array[wp.vec3],
    parts: wp.array[int],
    runners: int,
    peak: wp.array2d[float],
    guard: wp.array[int],
    subcells: wp.array4d[float],
    uneven: wp.array[float],
    side: int,
):
    w, b = wp.tid()
    part = parts[b]
    link = pose[w, part]
    known = wp.float32(0.0)
    if part == 1:
        known = peak[w, 1]
        if b < runners:
            known = wp.min(known, peak[w, 0])
    above = wp.float32(0.0)
    if side > 1:
        above = wp.max(uneven[w], 0.0)
    if not _reached(h, link, centre[b], half[b], dx, known, above, w):
        return
    n = h.shape[1] * side
    width = dx / float(side)
    nearest = wp.float32(0.0)
    deepest = wp.float32(0.0)
    last = first[b + 1] - 1
    for start in range(first[b], last + 1, _GROUP):
        for q in range(_GROUP):
            p = wp.transform_point(link, points[wp.min(start + q, last)])
            x = wp.clamp(p[0] / width + 0.5 * float(n - 1), 0.0, float(n - 1))
            y = wp.clamp(p[1] / width + 0.5 * float(n - 1), 0.0, float(n - 1))
            if b < runners:
                level = ground(h, subcells, side, w, int(x + 0.5), int(y + 0.5)) - p[2]
                nearest = wp.where(level > nearest, level, nearest)
            i, j = wp.min(int(x), n - 2), wp.min(int(y), n - 2)
            low = wp.lerp(
                ground(h, subcells, side, w, i, j),
                ground(h, subcells, side, w, i + 1, j),
                x - float(i),
            )
            high = wp.lerp(
                ground(h, subcells, side, w, i, j + 1),
                ground(h, subcells, side, w, i + 1, j + 1),
                x - float(i),
            )
            depth = wp.lerp(low, high, y - float(j)) - p[2]
            deepest = wp.where(depth > deepest, depth, deepest)
    if nearest > 0.0:
        wp.atomic_max(peak, w, 0, nearest)
    if deepest > 0.0:
        if part == 1:
            wp.atomic_max(peak, w, 1, deepest)
        else:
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


def _blocks(points):
    """Halve the samples along their longest side until every block is small."""
    if len(points) <= _BLOCK:
        return [points]
    points = points[np.argsort(points[:, np.ptp(points, axis=0).argmax()], kind="stable")]
    half = -(-len(points) // (2 * _BLOCK)) * _BLOCK
    return _blocks(points[:half]) + _blocks(points[half:])


class ContactScreen:
    """Screen bucket faces and unsupported links against the bed before each soil update.

    Steel is measured on the contact cells that push it.
    Neighbouring samples share a box, and a box that is clear of the soil below it is skipped.
    """

    def __init__(self, terrain):
        from hma.world.shell import _triangles

        dx = terrain.dx
        runners, walls = (
            _surface(np.vstack(list(_triangles(terrain.model, parts))), dx * 0.5)
            for parts in (("runner",), ("shell", "cheek"))
        )
        groups = [
            runners,
            walls,
            _surface(link_triangles("arm"), dx),
            _surface(link_triangles("boom"), dx),
            _house(terrain.model.geom("house_guard"), dx),
        ]
        groups = [_blocks(np.unique(g.astype(np.float32), axis=0)) for g in groups]
        parts = np.repeat(np.array([1, 1, 2, 3, 4], np.int32), [len(g) for g in groups])
        blocks = [block for g in groups for block in g]
        low, high = (np.array([f(b, axis=0) for b in blocks], float) for f in (np.min, np.max))
        first = np.r_[0, np.cumsum([len(b) for b in blocks])].astype(np.int32)
        self.peak = wp.zeros((terrain.count, 2), dtype=float, device=terrain.device)
        self.guard = wp.zeros(terrain.count, dtype=int, device=terrain.device)
        self._shape = terrain.count, len(blocks)
        vectors = np.vstack(blocks), 0.5 * (low + high), 0.5 * (high - low)
        points, centre, half = (wp.array(a, wp.vec3, device=terrain.device) for a in vectors)
        self._inputs = [
            dx,
            terrain.height,
            terrain.pose,
            points,
            wp.array(first, dtype=int, device=terrain.device),
            centre,
            half,
            wp.array(parts, dtype=int, device=terrain.device),
            len(groups[0]),
            self.peak,
            self.guard,
            terrain.tool._subcells,
            terrain.tool.uneven,
            terrain.shell.bed.parts,
        ]

    def observe(self):
        wp.launch(_overlap, self._shape, self._inputs, device=self.peak.device)

    def check(self):
        flags = self.guard.numpy()
        for i, part in enumerate(("arm", "boom", "upper")):
            worlds = np.flatnonzero(flags & (1 << i))
            if worlds.size:
                raise MachineFault(
                    f"Invalid unsupported soil contact on {part} in worlds {worlds}. Discard run."
                )
