"""Packet positions track mass centres. Impacts land in slot order on the post-cut bed.
Side spills can draw the work missing from a level fill from the bucket. Later landings can do so
only close to the outlet they left, while moving within 90 degrees of the lip's direction, and
together for a small part of the bucket's kinetic energy per step. The reach and the share are
assumptions.
"""

import math
from typing import Any

import warp as wp

from hma.machine.mass import FRONT
from hma.world.lanes import put, tally, wait_block

wp.set_module_options({"enable_backward": False})

F = wp.float64
_G = wp.constant(F(9.81))
_TIE = 2e-6
_PUSH = wp.constant(F(0.02 * 0.5 * FRONT["bucket"]))
_REACH = wp.constant(F(0.015))
STREAMS = 10
_ROUND = 128
_SUMS = 5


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
def contact(
    height: wp.array3d(dtype=float), w: int, p: wp.vec3d, v: wp.vec3d, dx: F, dt: F, ballistic: bool
):
    n = height.shape[1]
    half = F(0.5) * F(n)
    i = int(wp.floor(p[0] / dx + half))
    j = int(wp.floor(p[1] / dx + half))
    t = F(0.0)
    while True:
        if i < 0 or i >= n or j < 0 or j >= n:
            return t, 3
        h = F(height[w, i, j])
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
def fly(state: Flight, height: wp.array3d(dtype=float), dx: F, dt: F, w: int, k: int):
    """Move the packet of a slot for one step. An empty slot says so."""
    mass = state.particles[w, k, 3]
    if mass == F(0.0):
        return False
    p = wp.vec3d(state.particles[w, k, 0], state.particles[w, k, 1], state.particles[w, k, 2])
    v = state.velocity[w, k]
    if not wp.isfinite(p) or not wp.isfinite(v) or not wp.isfinite(mass) or mass < F(0.0):
        wp.atomic_max(state.error, w, 1)
        return True
    t, result = contact(height, w, p, v, dx, dt, True)
    if result > 0:
        wp.atomic_max(state.error, w, result)
        return True
    gravity = wp.vec3d(F(0.0), F(0.0), -_G)
    p += t * (v + (F(0.5) * t) * gravity)
    state.velocity[w, k] = v + t * gravity
    for axis in range(3):
        state.particles[w, k, axis] = p[axis]
    if result < 0:
        index = wp.atomic_add(state.count, w, 1)
        state.hits[w, index] = k
    return True


@wp.func
def fly_all(state: Flight, height: wp.array3d(dtype=float), dx: F, dt: F, w: int, lane: int):
    """Move the packets of a site from the newest slot back, until all that are live have moved."""
    slots = state.particles.shape[1]
    live = state.live[w]
    newest = state.cursor[w] - 1
    done = wp.int32(0)
    seen = wp.int32(0)
    while seen < live and done < slots:
        flew = wp.bool(False)
        if done + lane < slots:
            flew = fly(state, height, dx, dt, w, (newest - done - lane + slots) % slots)
        seen += tally(flew)[1]
        done += wp.block_dim()


@wp.kernel
def advance(state: Flight, height: wp.array3d(dtype=float), dx: F, dt: F, lanes: int):
    w, lane = wp.tid()
    if state.live[w] == 0:
        return
    for k in range(lane, state.particles.shape[1], lanes):
        fly(state, height, dx, dt, w, k)


@wp.func
def _pushed(launch: Launch, lane: int, point: wp.vec3d, velocity: wp.vec3d, cost: F):
    if lane > 1 or wp.dot(launch.speed, velocity) <= F(0.0):
        return False
    release = launch.cutter + F(2 * lane - 1) * launch.side
    limit = _PUSH * wp.length_sq(launch.speed)
    return wp.length(point - release) <= _REACH and launch.late_work + cost <= limit


@wp.func
def _weight(offset: wp.vec2, outward: wp.vec2, radius: float, margin: float, tie: float):
    taper = wp.max(0.0, radius - wp.length(offset))
    side = wp.max(0.0, margin + wp.dot(offset, outward))
    return F(taper * side), wp.min(taper, side) > tie


@wp.struct
class _Spot:
    """Where a packet comes down: the cells it can reach and the middle of it, in cells."""

    i: int
    j: int
    rows: int
    cols: int
    x: float
    y: float
    r: float
    margin: float
    tie: float
    outward: wp.vec2


@wp.func
def _spot(state: Flight, w: int, k: int, n: int, dx: F):
    out = _Spot()
    x = float(state.particles[w, k, 0] / dx) + 0.5 * float(n - 1)
    y = float(state.particles[w, k, 1] / dx) + 0.5 * float(n - 1)
    r = wp.max(1.0, 0.30 / float(dx))
    out.x = x
    out.y = y
    out.r = r
    out.tie = _TIE / float(dx)
    out.margin = wp.max(0.75, 0.06 / float(dx))
    out.outward = state.outward[w, k]
    out.i = wp.max(0, int(x - r))
    out.j = wp.max(0, int(y - r))
    out.rows = wp.max(0, wp.min(n, int(x + r) + 1) - out.i)
    out.cols = wp.max(0, wp.min(n, int(y + r) + 1) - out.j)
    return out


@wp.func
def _share(spot: _Spot, i: int, j: int):
    offset = wp.vec2(float(i) - spot.x, float(j) - spot.y)
    return _weight(offset, spot.outward, spot.r, spot.margin, spot.tie)


@wp.func
def _deposit(
    state: Flight,
    w: int,
    k: int,
    height: wp.array3d(dtype=float),
    compaction: wp.array3d(dtype=float),
    dx: F,
    kg_per_m: F,
    bed_change: wp.array(dtype=wp.float64),
    weights: Any,
    levels: Any,
    sums: Any,
    lane: int,
    lanes: int,
):
    """Land one packet. The lanes read and write the cells side by side, and one lane has each sum
    to itself, so it is added in the order of the cells."""
    spot = _spot(state, w, k, height.shape[1], dx)
    total_cells = spot.rows * spot.cols
    for q in range(lane, _SUMS, lanes):
        put(sums, q, F(wp.inf) if q == 3 else F(0.0))
    wait_block()
    for begin in range(0, total_cells, _ROUND):
        count = wp.min(_ROUND, total_cells - begin)
        for item in range(lane, count, lanes):
            i, j = spot.i + (begin + item) // spot.cols, spot.j + (begin + item) % spot.cols
            local, interior = _share(spot, i, j)
            put(weights, item, local if interior else -local)
            put(levels, item, F(height[w, i, j]) + F(0.5) * F(compaction[w, i, j]))
        wait_block()
        for q in range(lane, 5, lanes):
            value = sums[q]
            for item in range(count):
                local = wp.abs(weights[item])
                h = levels[item]
                if local > F(0.0):
                    if q == 0:
                        value += local
                    elif q == 1:
                        value += local * h
                    elif q == 2:
                        value += local * local
                    elif q == 3:
                        if weights[item] > F(0.0):
                            value = wp.min(value, h)
                    elif not wp.isfinite(h):
                        value = F(1.0)
            put(sums, q, value)
        wait_block()
    weight = sums[0]
    bottom = sums[3]
    if sums[4] != F(0.0) or not wp.isfinite(bottom):
        if lane == 0:
            state.error[w] = 1
        return
    mass = state.particles[w, k, 3]
    scale = mass / (kg_per_m * weight)
    head = state.particles[w, k, 2] + wp.length_sq(state.velocity[w, k]) / (F(2.0) * _G)
    excess = (sums[1] + F(0.5) * scale * sums[2]) / weight - head
    spread = F(1.0)
    level = F(0.0)
    if excess > F(0.0):
        total_depth = mass / kg_per_m
        level = total_depth
        while True:
            wait_block()
            for q in range(lane, 4, lanes):
                put(sums, q, total_depth if q == 0 else F(0.0))
            wait_block()
            for begin in range(0, total_cells, _ROUND):
                count = wp.min(_ROUND, total_cells - begin)
                for item in range(lane, count, lanes):
                    i, j = spot.i + (begin + item) // spot.cols, spot.j + (begin + item) % spot.cols
                    _, interior = _share(spot, i, j)
                    put(weights, item, F(1.0) if interior else F(0.0))
                    h = F(height[w, i, j]) + F(0.5) * F(compaction[w, i, j]) - bottom
                    put(levels, item, h)
                wait_block()
                for q in range(lane, 4, lanes):
                    value = sums[q]
                    for item in range(count):
                        h = levels[item]
                        if h < level and weights[item] != F(0.0):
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
            cells = sums[2]
            level = sums[0] / cells
            if sums[3] <= level:
                minimum = bottom + F(0.5) * (cells * level * level - sums[1]) / total_depth
                shortfall = minimum - head
                cost = mass * _G * wp.max(F(0.0), shortfall)
                if lane == 0:
                    _charge(state, w, k, cost)
                wait_block()
                if state.error[w] != 0:
                    return
                spread = F(0.0)
                if shortfall < F(0.0):
                    spread = -shortfall / (excess - shortfall)
                break
    for begin in range(0, total_cells, _ROUND):
        count = wp.min(_ROUND, total_cells - begin)
        for item in range(lane, count, lanes):
            i, j = spot.i + (begin + item) // spot.cols, spot.j + (begin + item) % spot.cols
            local, interior = _share(spot, i, j)
            put(levels, item, F(0.0))
            if local > F(0.0):
                depth = spread * scale * local
                if spread < F(1.0) and interior:
                    h = F(height[w, i, j]) + F(0.5) * F(compaction[w, i, j]) - bottom
                    depth += (F(1.0) - spread) * wp.max(F(0.0), level - h)
                before = F(height[w, i, j])
                height[w, i, j] += float(depth)
                put(levels, item, F(height[w, i, j]) - before)
        wait_block()
        if lane == 0 and bed_change:
            for item in range(count):
                bed_change[w] += levels[item]
        wait_block()
    if lane == 0:
        state.airborne[w] -= mass
        state.live[w] -= 1
        for axis in range(4):
            state.particles[w, k, axis] = F(0.0)


@wp.func
def _charge(state: Flight, w: int, k: int, cost: F):
    """Book the work missing from a level fill to the bucket."""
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
def settle(
    state: Flight,
    height: wp.array3d(dtype=float),
    dx: F,
    kg_per_m: F,
    compaction: wp.array3d(dtype=float),
    bed_change: wp.array(dtype=wp.float64),
    w: int,
    lane: int,
    lanes: int,
):
    """Land what reached the ground in this step, in slot order."""
    weights = wp.tile_empty(shape=_ROUND, dtype=F, storage="shared")
    levels = wp.tile_empty(shape=_ROUND, dtype=F, storage="shared")
    sums = wp.tile_empty(shape=_SUMS, dtype=F, storage="shared")
    count = state.count[w]
    failed = state.error[w] != 0
    wait_block()
    if lane == 0:
        state.count[w] = 0
    if failed:
        return
    if lane == 0:
        for i in range(1, count):
            k = state.hits[w, i]
            j = i
            while j > 0:
                previous = state.hits[w, j - 1]
                if previous < k:
                    break
                state.hits[w, j] = previous
                j -= 1
            state.hits[w, j] = k
    wait_block()
    for i in range(count):
        k = state.hits[w, i]
        _deposit(
            state,
            w,
            k,
            height,
            compaction,
            dx,
            kg_per_m,
            bed_change,
            weights,
            levels,
            sums,
            lane,
            lanes,
        )
        wait_block()
        if state.error[w] != 0:
            return
    if lane == 0:
        state.launch[w].spill_end = 0
        if state.live[w] == 0:
            state.airborne[w] = F(0.0)


@wp.kernel
def land(
    state: Flight,
    height: wp.array3d(dtype=float),
    dx: F,
    kg_per_m: F,
    compaction: wp.array3d(dtype=float),
    bed_change: wp.array(dtype=wp.float64),
):
    settle(state, height, dx, kg_per_m, compaction, bed_change, wp.tid(), 0, 1)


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
