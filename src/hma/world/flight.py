"""Packet positions track mass centres. Impacts follow the rising post-cut surface.
Side spills can draw the work missing from a level fill from the bucket. Later landings can do so
only close to the outlet they left, while moving within 90 degrees of the lip's direction, and
together for a small part of the bucket's kinetic energy per step. The reach and the share are
assumptions.
"""

import math
from typing import Any

import warp as wp

from hma.machine.mass import FRONT
from hma.world.column import CELL, SAMPLES, SIDE, ground
from hma.world.lanes import fused, product, put, wait_block

wp.set_module_options({"enable_backward": False})

F = wp.float64
_G = wp.constant(F(9.81))
_TIE = 2e-6
_PUSH = wp.constant(F(0.02 * 0.5 * FRONT["bucket"]))
_REACH = wp.constant(F(0.015))
STREAMS = 10
_ROUND = 256
_SUMS = 5
_Parts = wp.types.vector(length=SAMPLES, dtype=wp.float32)


@wp.struct
class Launch:
    dumped: F
    momentum: wp.vec3d
    angular: wp.vec3d
    spill_end: int
    spill_work: F
    late_work: F
    cutter: wp.vec3d
    side: wp.vec3d
    speed: wp.vec3d


@wp.struct
class Flight:
    launch: wp.array(dtype=Launch)
    particles: wp.array3d(dtype=F)
    velocity: wp.array2d(dtype=wp.vec3d)
    outward: wp.array2d(dtype=wp.vec2)
    airborne: wp.array(dtype=F)
    required_work: wp.array(dtype=F)
    phase: wp.array(dtype=F)
    cursor: wp.array(dtype=int)
    live: wp.array(dtype=int)
    hits: wp.array2d(dtype=int)
    count: wp.array(dtype=int)
    error: wp.array(dtype=int)


def allocate(count, dt, device):
    slots = STREAMS * math.ceil(3.0 / dt)
    state = Flight()
    state.launch = wp.zeros(count, dtype=Launch, device=device)
    state.particles = wp.zeros((count, slots, 4), dtype=F, device=device)
    state.velocity = wp.zeros((count, slots), dtype=wp.vec3d, device=device)
    state.outward = wp.zeros((count, slots), dtype=wp.vec2, device=device)
    state.airborne = wp.zeros(count, dtype=F, device=device)
    state.required_work = wp.zeros_like(state.airborne)
    state.phase = wp.zeros_like(state.airborne)
    state.cursor = wp.zeros(count, dtype=int, device=device)
    state.live = wp.zeros_like(state.cursor)
    state.hits = wp.empty((count, slots), dtype=int, device=device)
    state.count = wp.zeros_like(state.cursor)
    state.error = wp.zeros_like(state.cursor)
    return state


@wp.func
def emit(
    state: Flight,
    w: int,
    lane: int,
    point: wp.vec3d,
    speed: wp.vec3d,
    mass: F,
    outward: wp.vec3,
):
    k = state.cursor[w] + lane
    if state.particles[w, k, 3] != F(0.0):
        state.error[w] = 2
        return
    for axis in range(3):
        state.particles[w, k, axis] = point[axis]
    state.particles[w, k, 3] = mass
    state.velocity[w, k] = speed
    state.outward[w, k] = wp.vec2(outward[0], outward[1])
    state.airborne[w] += mass
    state.live[w] += 1
    launch = state.launch[w]
    if lane >= 2:
        launch.dumped += mass
    else:
        launch.spill_end = state.cursor[w] + 2
    momentum = mass * speed
    launch.momentum += momentum
    launch.angular += wp.cross(point, momentum)
    state.launch[w] = launch


@wp.func
def _crossing(x: F, v: F, i: int, n: int, dx: F, dt: F):
    if v == F(0.0):
        return dt
    face = i + int(v > F(0.0))
    return ((F(face) - F(0.5) * F(n)) * dx - x) / v


@wp.func
def _divided(subcells: wp.array4d(dtype=float), dx: F):
    """Contact cells along a side of a column whose parts are kept."""
    if subcells and dx > F(1.001 * CELL):
        return SIDE
    return 1


@wp.func
def contact(
    height: wp.array3d(dtype=float),
    subcells: wp.array4d(dtype=float),
    w: int,
    p: wp.vec3d,
    v: wp.vec3d,
    width: F,
    dt: F,
    ballistic: bool,
):
    parts = _divided(subcells, width)
    n, dx = height.shape[1] * parts, width / F(parts)
    half = F(0.5) * F(n)
    i = int(wp.floor(p[0] / dx + half))
    j = int(wp.floor(p[1] / dx + half))
    t = F(0.0)
    while True:
        if i < 0 or i >= n or j < 0 or j >= n:
            return t, 3
        h = F(ground(height, subcells, parts, w, i, j))
        if not wp.isfinite(h):
            return t, 1
        tx = _crossing(p[0], v[0], i, n, dx, dt)
        ty = _crossing(p[1], v[1], j, n, dx, dt)
        end = wp.clamp(wp.min(tx, ty), t, dt)
        if ballistic:
            z = p[2] + t * (v[2] - F(0.5) * _G * t)
            if z < h or (z == h and v[2] <= _G * t):
                return t, -1
            if end > F(0.0) and p[2] + end * (v[2] - F(0.5) * _G * end) <= h:
                root = wp.sqrt(wp.max(F(0.0), v[2] * v[2] + F(2.0) * _G * (p[2] - h)))
                return (v[2] + root) / _G, -1
        elif p[2] + wp.min(t * v[2], end * v[2]) < h:
            return t, -1
        t = end
        if t >= dt:
            break
        if tx <= ty:
            i += 1 if v[0] > F(0.0) else -1
        if ty <= tx:
            j += 1 if v[1] > F(0.0) else -1
    return dt, 0


@wp.func
def _pushed(launch: Launch, lane: int, point: wp.vec3d, velocity: wp.vec3d, cost: F):
    if lane > 1 or wp.dot(launch.speed, velocity) <= F(0.0):
        return False
    release = launch.cutter + F(2 * lane - 1) * launch.side
    limit = _PUSH * wp.length_sq(launch.speed)
    return wp.length(point - release) <= _REACH and launch.late_work + cost <= limit


@wp.func
def _weight(offset: wp.vec2, outward: wp.vec2, radius: float, margin: float, tie: float):
    """The share of a packet a cell takes. Each product rounds the same way wherever this is used."""
    apart = fused(offset[1], offset[1], product(offset[0], offset[0]))
    taper = wp.max(0.0, radius - wp.sqrt(apart))
    ahead = fused(outward[1], offset[1], product(outward[0], offset[0]))
    side = wp.max(0.0, margin + ahead)
    return F(taper * side), wp.min(taper, side) > tie


@wp.func
def _middle(
    height: wp.array3d(dtype=float),
    compaction: wp.array3d(dtype=float),
    subcells: wp.array4d(dtype=float),
    parts: int,
    w: int,
    row: int,
    col: int,
):
    """Height halfway through the soil that a shortened column would regain by mixing."""
    shortening = compaction[w, row // parts, col // parts]
    return F(ground(height, subcells, parts, w, row, col)) + F(0.5) * F(shortening)


@wp.struct
class _Spot:
    """Where a packet comes down: the cells it can reach and its middle among them."""

    row: int
    col: int
    rows: int
    cols: int
    x: float
    y: float
    radius: float
    margin: float
    tie: float
    outward: wp.vec2


@wp.func
def _spot(state: Flight, w: int, k: int, n: int, cell: F):
    out = _Spot()
    x = float(state.particles[w, k, 0] / cell) + 0.5 * float(n - 1)
    y = float(state.particles[w, k, 1] / cell) + 0.5 * float(n - 1)
    r = wp.max(1.0, 0.30 / float(cell))
    out.x = x
    out.y = y
    out.radius = r
    out.tie = _TIE / float(cell)
    out.margin = wp.max(0.75, 0.06 / float(cell))
    out.outward = state.outward[w, k]
    out.row = wp.max(0, int(x - r))
    out.col = wp.max(0, int(y - r))
    out.rows = wp.max(0, wp.min(n, int(x + r) + 1) - out.row)
    out.cols = wp.max(0, wp.min(n, int(y + r) + 1) - out.col)
    return out


@wp.func
def _share(spot: _Spot, row: int, col: int):
    offset = wp.vec2(float(row) - spot.x, float(col) - spot.y)
    return _weight(offset, spot.outward, spot.radius, spot.margin, spot.tie)


@wp.func
def _laid(spot: _Spot, row: int, col: int):
    """The same share as soil is laid, which has always rounded its products the other way round."""
    offset = wp.vec2(float(col) - spot.y, float(row) - spot.x)
    outward = wp.vec2(spot.outward[1], spot.outward[0])
    return _weight(offset, outward, spot.radius, spot.margin, spot.tie)


@wp.func
def _charge(state: Flight, w: int, k: int, cost: F):
    """Take the work a level fill is short of from the bucket that pushed the soil."""
    state.required_work[w] += cost
    end = state.launch[w].spill_end
    if k >= end - 2 and k < end:
        state.launch[w].spill_work += cost
    elif cost > F(0.0):
        point = wp.vec3d(
            state.particles[w, k, 0], state.particles[w, k, 1], state.particles[w, k, 2]
        )
        if not _pushed(state.launch[w], k % STREAMS, point, state.velocity[w, k], cost):
            state.error[w] = 4
            return
        state.launch[w].late_work += cost
        state.launch[w].spill_work += cost


@wp.func
def _deposit(
    state: Flight,
    w: int,
    k: int,
    height: wp.array3d(dtype=float),
    compaction: wp.array3d(dtype=float),
    subcells: wp.array4d(dtype=float),
    uneven: wp.array(dtype=float),
    dx: F,
    kg_per_m: F,
    bed_change: wp.array(dtype=wp.float64),
    shares: Any,
    levels: Any,
    sums: Any,
    lane: int,
    lanes: int,
):
    """Land one packet. The lanes work out the cells, and one adds up each sum in their order."""
    laid = _Parts()
    parts = _divided(subcells, dx)
    n, cell = height.shape[1] * parts, dx / F(parts)
    spot = _spot(state, w, k, n, cell)
    size = spot.rows * spot.cols
    for q in range(lane, _SUMS, lanes):
        put(sums, q, F(wp.inf) if q == 3 else F(0.0))
    wait_block()
    for begin in range(0, size, _ROUND):
        count = wp.min(_ROUND, size - begin)
        for item in range(lane, count, lanes):
            row = spot.row + (begin + item) // spot.cols
            col = spot.col + (begin + item) % spot.cols
            local, interior = _share(spot, row, col)
            put(shares, item, local if interior else -local)
            if local > F(0.0):
                put(levels, item, _middle(height, compaction, subcells, parts, w, row, col))
        wait_block()
        for q in range(lane, _SUMS, lanes):
            value = sums[q]
            for item in range(count):
                share = shares[item]
                local = wp.abs(share)
                if local > F(0.0):
                    h = levels[item]
                    if q == 0:
                        value += local
                    elif q == 1:
                        value += local * h
                    elif q == 2:
                        value += local * local
                    elif q == 3:
                        if share > F(0.0):
                            value = wp.min(value, h)
                    elif not wp.isfinite(h):
                        value = F(1.0)
            put(sums, q, value)
        wait_block()
    weight, moment, squared, bottom = sums[0], sums[1], sums[2], sums[3]
    if sums[4] != F(0.0) or not wp.isfinite(bottom):
        if lane == 0:
            state.error[w] = 1
        return
    mass = state.particles[w, k, 3]
    kg = kg_per_m / F(parts * parts)
    scale = mass / (kg * weight)
    head = state.particles[w, k, 2] + wp.length_sq(state.velocity[w, k]) / (F(2.0) * _G)
    excess = (moment + F(0.5) * scale * squared) / weight - head
    spread = F(1.0)
    level = F(0.0)
    if excess > F(0.0):
        total_depth = mass / kg
        level = total_depth
        while True:
            wait_block()
            for q in range(lane, 4, lanes):
                put(sums, q, total_depth if q == 0 else F(0.0))
            wait_block()
            for begin in range(0, size, _ROUND):
                count = wp.min(_ROUND, size - begin)
                for item in range(lane, count, lanes):
                    row = spot.row + (begin + item) // spot.cols
                    col = spot.col + (begin + item) % spot.cols
                    h = _middle(height, compaction, subcells, parts, w, row, col) - bottom
                    _, interior = _share(spot, row, col)
                    put(shares, item, F(1.0) if h < level and interior else F(0.0))
                    put(levels, item, h)
                wait_block()
                for q in range(lane, 4, lanes):
                    value = sums[q]
                    for item in range(count):
                        if shares[item] != F(0.0):
                            h = levels[item]
                            if q == 0:
                                value += h
                            elif q == 1:
                                value += h * h
                            elif q == 2:
                                value += F(1.0)
                            else:
                                value = wp.max(value, h)
                    put(sums, q, value)
                wait_block()
            squares, cells = sums[1], sums[2]
            level = sums[0] / cells
            if sums[3] <= level:
                minimum = bottom + F(0.5) * (cells * level * level - squares) / total_depth
                shortfall = minimum - head
                if lane == 0:
                    _charge(state, w, k, mass * _G * wp.max(F(0.0), shortfall))
                wait_block()
                if state.error[w] != 0:
                    return
                spread = F(0.0)
                if shortfall < F(0.0):
                    spread = -shortfall / (excess - shortfall)
                break
    first, side = spot.row // parts, spot.col // parts
    rows = (spot.row + spot.rows - 1) // parts + 1 - first
    cols = (spot.col + spot.cols - 1) // parts + 1 - side
    for begin in range(0, rows * cols, _ROUND):
        count = wp.min(_ROUND, rows * cols - begin)
        for item in range(lane, count, lanes):
            i, j = first + (begin + item) // cols, side + (begin + item) % cols
            before = height[w, i, j]
            total = F(0.0)
            peak = wp.float32(-2.0)
            for part in range(parts * parts):
                row, col = i * parts + part // parts, j * parts + part % parts
                local, interior = _laid(spot, row, col)
                depth = F(0.0)
                if local > F(0.0):
                    depth = spread * scale * local
                    if spread < F(1.0) and interior:
                        h = _middle(height, compaction, subcells, parts, w, row, col) - bottom
                        depth += (F(1.0) - spread) * wp.max(F(0.0), level - h)
                if parts > 1:
                    lifted = ground(height, subcells, parts, w, row, col) + float(depth)
                    peak = wp.max(peak, lifted)
                    laid[part] = lifted
                total += depth
            if total > F(0.0):
                height[w, i, j] += float(total / F(parts * parts))
                if parts > 1:
                    for part in range(SAMPLES):
                        subcells[w, i, j, part] = laid[part]
                    subcells[w, i, j, SAMPLES] = height[w, i, j]
                    if peak - height[w, i, j] > uneven[w]:
                        wp.atomic_max(uneven, w, peak - height[w, i, j])
            if bed_change:
                put(levels, item, F(height[w, i, j]) - F(before))
        wait_block()
        if bed_change and lane == 0:
            for item in range(count):
                bed_change[w] += levels[item]
        wait_block()
    if lane == 0:
        state.airborne[w] -= mass
        state.live[w] -= 1
        for axis in range(4):
            state.particles[w, k, axis] = F(0.0)


@wp.func
def _sooner(t: F, z: F, k: int, at: F, low: F, selected: int):
    """Whether one packet lands before another, the lower and then the older one at a tie."""
    return t < at or (t == at and (z < low or (z == low and k < selected)))


@wp.func
def resolve(
    state: Flight,
    height: wp.array3d(dtype=float),
    compaction: wp.array3d(dtype=float),
    subcells: wp.array4d(dtype=float),
    uneven: wp.array(dtype=float),
    dx: F,
    dt: F,
    kg: F,
    change: wp.array(dtype=F),
    w: int,
    lane: int,
):
    """Advance to first contact, then retest against the bed as it rises from below."""
    lanes = wp.block_dim()
    shares = wp.tile_empty(shape=_ROUND, dtype=F, storage="shared")
    levels = wp.tile_empty(shape=_ROUND, dtype=F, storage="shared")
    picks = wp.tile_empty(shape=_ROUND, dtype=int, storage="shared")
    flaws = wp.tile_empty(shape=_ROUND, dtype=int, storage="shared")
    sums = wp.tile_empty(shape=_SUMS, dtype=F, storage="shared")
    n = state.count[w]
    wait_block()
    if lane == 0:
        state.count[w] = 0
        if n != state.live[w]:
            state.error[w] = 1
    wait_block()
    g = wp.vec3d(F(0.0), F(0.0), -_G)
    clock = F(0.0)
    none = state.particles.shape[1]
    while n > 0 and state.error[w] == 0:
        at = dt
        low = F(wp.inf)
        index = wp.int32(none)
        selected = wp.int32(none)
        flaw = wp.int32(0)
        for j in range(lane, n, lanes):
            k = state.hits[w, j]
            x = wp.vec3d(
                state.particles[w, k, 0], state.particles[w, k, 1], state.particles[w, k, 2]
            )
            v = state.velocity[w, k]
            m = state.particles[w, k, 3]
            if not wp.isfinite(x) or not wp.isfinite(v) or not wp.isfinite(m) or m <= F(0.0):
                flaw, index = 1, j
                break
            p = x + clock * (v + F(0.5) * clock * g)
            delay, flag = contact(height, subcells, w, p, v + clock * g, dx, dt - clock, True)
            if flag > 0:
                flaw, index = flag, j
                break
            if flag < 0:
                t = wp.clamp(clock + delay, clock, dt)
                z = x[2] + t * (v[2] - F(0.5) * t * _G)
                if _sooner(t, z, k, at, low, selected):
                    at = t
                    low = z
                    index = j
                    selected = k
        put(shares, lane, at)
        put(levels, lane, low)
        put(picks, lane, index)
        put(flaws, lane, flaw)
        wait_block()
        if lane == 0:
            broken = wp.int32(none)
            for other in range(wp.min(lanes, n)):
                j, wrong = picks[other], flaws[other]
                if wrong != 0:
                    if j < broken:
                        broken, flaw = j, wrong
                elif j < none:
                    k = state.hits[w, j]
                    if _sooner(shares[other], levels[other], k, at, low, selected):
                        at = shares[other]
                        low = levels[other]
                        index = j
                        selected = k
            if broken < none:
                state.error[w] = flaw
            put(shares, 0, at)
            put(picks, 0, index)
        wait_block()
        if state.error[w] != 0:
            return
        at, index = shares[0], picks[0]
        for j in range(lane, n, lanes):
            if index == none or index == j:
                k = state.hits[w, j]
                delta = at * (state.velocity[w, k] + F(0.5) * at * g)
                for c in range(3):
                    state.particles[w, k, c] += delta[c]
                state.velocity[w, k] += at * g
        wait_block()
        if index == none:
            break
        clock = at
        _deposit(
            state,
            w,
            state.hits[w, index],
            height,
            compaction,
            subcells,
            uneven,
            dx,
            kg,
            change,
            shares,
            levels,
            sums,
            lane,
            lanes,
        )
        n -= 1
        wait_block()
        if lane == 0:
            state.hits[w, index] = state.hits[w, n]
        wait_block()
    if lane == 0 and state.error[w] == 0:
        state.launch[w].spill_end = 0
        if state.live[w] == 0:
            state.airborne[w] = F(0.0)


@wp.kernel
def clear(mask: wp.array(dtype=wp.bool), state: Flight):
    w, k = wp.tid()
    if mask[w]:
        for axis in range(4):
            state.particles[w, k, axis] = F(0.0)
        state.velocity[w, k] = wp.vec3d()
        state.outward[w, k] = wp.vec2()
        if k == 0:
            state.launch[w] = Launch()
            state.airborne[w] = F(0.0)
            state.required_work[w] = F(0.0)
            state.phase[w] = F(0.0)
            state.cursor[w] = 0
            state.live[w] = 0
            state.count[w] = 0
            state.error[w] = 0
