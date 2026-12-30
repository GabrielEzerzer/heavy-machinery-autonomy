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
from hma.world.lanes import wait_block

wp.set_module_options({"enable_backward": False})

F = wp.float64
_G = wp.constant(F(9.81))
_TIE = 2e-6
_PUSH = wp.constant(F(0.02 * 0.5 * FRONT["bucket"]))
_REACH = wp.constant(F(0.015))
STREAMS = 10
_AHEAD = 10
WINDOW = 26 * 26
_Masses = wp.types.vector(length=_AHEAD, dtype=F)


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
class Release:
    """What a site lets go of in a step, gathered before it is stored."""

    launch: Launch
    airborne: F
    phase: F
    cursor: int
    live: int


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
def held(state: Flight, w: int):
    """What the slots of the next packets hold. They are free unless the buffer has run over."""
    out = _Masses()
    first = state.cursor[w]
    for lane in range(STREAMS):
        out[lane] = state.particles[w, first + lane, 3]
    return out


@wp.func
def emit(
    state: Flight,
    w: int,
    lane: int,
    old: F,
    release: Release,
    point: wp.vec3d,
    speed: wp.vec3d,
    mass: F,
    outward: wp.vec3,
):
    out = release
    if old != F(0.0):
        state.error[w] = 2
        return out
    k = release.cursor + lane
    for axis in range(3):
        state.particles[w, k, axis] = point[axis]
    state.particles[w, k, 3] = mass
    state.velocity[w, k] = speed
    state.outward[w, k] = wp.vec2(outward[0], outward[1])
    out.airborne += mass
    out.live += 1
    if lane >= 2:
        out.launch.dumped += mass
    else:
        out.launch.spill_end = release.cursor + 2
    momentum = mass * speed
    out.launch.momentum += momentum
    out.launch.angular += wp.cross(point, momentum)
    return out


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
    mass = state.particles[w, k, 3]
    if mass == F(0.0):
        return
    p = wp.vec3d(state.particles[w, k, 0], state.particles[w, k, 1], state.particles[w, k, 2])
    v = state.velocity[w, k]
    if not wp.isfinite(p) or not wp.isfinite(v) or not wp.isfinite(mass) or mass < F(0.0):
        wp.atomic_max(state.error, w, 1)
        return
    t, result = contact(height, w, p, v, dx, dt, True)
    if result > 0:
        wp.atomic_max(state.error, w, result)
        return
    gravity = wp.vec3d(F(0.0), F(0.0), -_G)
    p += t * (v + (F(0.5) * t) * gravity)
    state.velocity[w, k] = v + t * gravity
    for axis in range(3):
        state.particles[w, k, axis] = p[axis]
    if result < 0:
        index = wp.atomic_add(state.count, w, 1)
        state.hits[w, index] = k


@wp.func
def fly_all(
    state: Flight, height: wp.array3d(dtype=float), dx: F, dt: F, w: int, lane: int, lanes: int
):
    """Move a lane's share of the packets. It asks for several masses before it waits for one."""
    slots = state.particles.shape[1]
    for first in range(lane, slots, _AHEAD * lanes):
        masses = _Masses()
        for j in range(_AHEAD):
            masses[j] = state.particles[w, wp.min(first + j * lanes, slots - 1), 3]
        for j in range(_AHEAD):
            if masses[j] != F(0.0) and first + j * lanes < slots:
                fly(state, height, dx, dt, w, first + j * lanes)


@wp.kernel
def advance(state: Flight, height: wp.array3d(dtype=float), dx: F, dt: F, lanes: int):
    w, lane = wp.tid()
    if state.live[w] == 0:
        return
    fly_all(state, height, dx, dt, w, lane, lanes)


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


@wp.func_native("tile.data(i) = value;")
def _put(tile: Any, i: int, value: Any):
    """Write to block memory without the barrier that comes with an assignment in Warp."""


@wp.func
def _deposit(
    state: Flight,
    w: int,
    k: int,
    lane: int,
    lanes: int,
    tops: Any,
    packed: Any,
    height: wp.array3d(dtype=float),
    compaction: wp.array3d(dtype=float),
    dx: F,
    kg_per_m: F,
    bed_change: wp.array(dtype=wp.float64),
):
    n = height.shape[1]
    x = float(state.particles[w, k, 0] / dx) + 0.5 * float(n - 1)
    y = float(state.particles[w, k, 1] / dx) + 0.5 * float(n - 1)
    outward = state.outward[w, k]
    tie = _TIE / float(dx)
    margin = wp.max(0.75, 0.06 / float(dx))
    r = wp.max(1.0, 0.30 / float(dx))
    i0, i1 = wp.max(0, int(x - r)), wp.min(n, int(x + r) + 1)
    j0, j1 = wp.max(0, int(y - r)), wp.min(n, int(y + r) + 1)
    wide = j1 - j0
    for item in range(lane, wp.max(0, i1 - i0) * wide, lanes):
        i, j = i0 + item // wide, j0 + item % wide
        _put(tops, item, height[w, i, j])
        _put(packed, item, compaction[w, i, j])
    wait_block()
    if lane > 0:
        return
    weight = F(0.0)
    moment = F(0.0)
    squared = F(0.0)
    bottom = F(wp.inf)
    for i in range(i0, i1):
        for j in range(j0, j1):
            offset = wp.vec2(float(i) - x, float(j) - y)
            local, interior = _weight(offset, outward, r, margin, tie)
            if local > F(0.0):
                item = (i - i0) * wide + j - j0
                h = F(tops[item]) + F(0.5) * F(packed[item])
                if not wp.isfinite(h):
                    state.error[w] = 1
                    return
                weight += local
                moment += local * h
                squared += local * local
                if interior:
                    bottom = wp.min(bottom, h)
    if not wp.isfinite(bottom):
        state.error[w] = 1
        return
    mass = state.particles[w, k, 3]
    scale = mass / (kg_per_m * weight)
    head = state.particles[w, k, 2] + wp.length_sq(state.velocity[w, k]) / (F(2.0) * _G)
    excess = (moment + F(0.5) * scale * squared) / weight - head
    spread = F(1.0)
    level = F(0.0)
    if excess > F(0.0):
        total_depth = mass / kg_per_m
        level = total_depth
        while True:
            total = total_depth
            squares = F(0.0)
            cells = F(0.0)
            highest = F(0.0)
            for i in range(i0, i1):
                for j in range(j0, j1):
                    item = (i - i0) * wide + j - j0
                    h = F(tops[item]) + F(0.5) * F(packed[item]) - bottom
                    offset = wp.vec2(float(i) - x, float(j) - y)
                    _, interior = _weight(offset, outward, r, margin, tie)
                    if h < level and interior:
                        total += h
                        squares += h * h
                        cells += F(1.0)
                        highest = wp.max(highest, h)
            level = total / cells
            if highest <= level:
                minimum = bottom + F(0.5) * (cells * level * level - squares) / total_depth
                shortfall = minimum - head
                cost = mass * _G * wp.max(F(0.0), shortfall)
                state.required_work[w] += cost
                end = state.launch[w].spill_end
                if k >= end - 2 and k < end:
                    state.launch[w].spill_work += cost
                elif cost > F(0.0):
                    point = wp.vec3d(
                        state.particles[w, k, 0], state.particles[w, k, 1], state.particles[w, k, 2]
                    )
                    speed = state.velocity[w, k]
                    if not _pushed(state.launch[w], k % STREAMS, point, speed, cost):
                        state.error[w] = 4
                        return
                    state.launch[w].late_work += cost
                    state.launch[w].spill_work += cost
                spread = F(0.0)
                if shortfall < F(0.0):
                    spread = -shortfall / (excess - shortfall)
                break
    for i in range(i0, i1):
        for j in range(j0, j1):
            offset = wp.vec2(float(i) - x, float(j) - y)
            local, interior = _weight(offset, outward, r, margin, tie)
            if local > F(0.0):
                item = (i - i0) * wide + j - j0
                depth = spread * scale * local
                if spread < F(1.0) and interior:
                    h = F(tops[item]) + F(0.5) * F(packed[item]) - bottom
                    depth += (F(1.0) - spread) * wp.max(F(0.0), level - h)
                before = tops[item]
                after = before + float(depth)
                height[w, i, j] = after
                if bed_change:
                    bed_change[w] += F(after) - F(before)
    state.airborne[w] -= mass
    state.live[w] -= 1
    for axis in range(4):
        state.particles[w, k, axis] = F(0.0)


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
    tops: Any,
    packed: Any,
):
    """Land what reached the ground in this step, in slot order.

    The first lane lands it. The others only fetch the columns around each packet for it.
    """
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
    for i in range(count):
        wait_block()
        k = state.hits[w, i]
        _deposit(
            state,
            w,
            k,
            lane,
            lanes,
            tops,
            packed,
            height,
            compaction,
            dx,
            kg_per_m,
            bed_change,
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
    tops = wp.tile_empty(shape=WINDOW, dtype=float, storage="shared")
    packed = wp.tile_empty(shape=WINDOW, dtype=float, storage="shared")
    w = wp.tid()
    settle(state, height, dx, kg_per_m, compaction, bed_change, w, 0, 1, tops, packed)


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
