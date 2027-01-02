"""Packet positions track mass centres. Side spill deposits in layers as new contacts occur.
Side spills can draw the work missing from a level fill from the bucket. Later landings can do so
only close to the outlet they left, while moving within 90 degrees of the lip's direction, and
together for a small part of the bucket's kinetic energy per step. The reach and the share are
assumptions.
"""

import math

import warp as wp

from hma.machine.mass import FRONT

wp.set_module_options({"enable_backward": False})

F = wp.float64
_G = wp.constant(F(9.81))
_TIE = 2e-6
_PUSH = wp.constant(F(0.02 * 0.5 * FRONT["bucket"]))
_REACH = wp.constant(F(0.015))
STREAMS = 10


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
    spill: wp.array(dtype=int)
    began: wp.array2d(dtype=F)
    credit: wp.array2d(dtype=F)
    layers: wp.array2d(dtype=int)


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
    state.spill = wp.zeros_like(state.error)
    state.credit = wp.zeros((count, slots), dtype=F, device=device)
    state.began = wp.empty((count, slots), dtype=F, device=device)
    state.layers = wp.empty_like(state.hits)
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
        state.spill[w] += 1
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
    portions: int,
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
    weight = F(0.0)
    moment = F(0.0)
    squared = F(0.0)
    bottom = F(wp.inf)
    for i in range(i0, i1):
        for j in range(j0, j1):
            offset = wp.vec2(float(i) - x, float(j) - y)
            local, interior = _weight(offset, outward, r, margin, tie)
            if local > F(0.0):
                h = F(height[w, i, j]) + F(0.5) * F(compaction[w, i, j])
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
    mass = state.particles[w, k, 3] / F(portions)
    scale = mass / (kg_per_m * weight)
    head = state.particles[w, k, 2] + wp.length_sq(state.velocity[w, k]) / (F(2.0) * _G)
    head += state.credit[w, k] / (mass * _G)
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
                    h = F(height[w, i, j]) + F(0.5) * F(compaction[w, i, j]) - bottom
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
    energy = mass * _G * head
    for i in range(i0, i1):
        for j in range(j0, j1):
            offset = wp.vec2(float(i) - x, float(j) - y)
            local, interior = _weight(offset, outward, r, margin, tie)
            if local > F(0.0):
                depth = spread * scale * local
                if spread < F(1.0) and interior:
                    h = F(height[w, i, j]) + F(0.5) * F(compaction[w, i, j]) - bottom
                    depth += (F(1.0) - spread) * wp.max(F(0.0), level - h)
                before = F(height[w, i, j])
                if portions > 1:
                    energy -= (
                        _G * kg_per_m * depth * (before + F(0.5) * (F(compaction[w, i, j]) + depth))
                    )
                height[w, i, j] += float(depth)
                if bed_change:
                    bed_change[w] += F(height[w, i, j]) - before
    state.credit[w, k] = wp.max(F(0.0), energy) if portions > 1 else F(0.0)
    state.airborne[w] -= mass
    if portions > 1:
        state.particles[w, k, 3] -= mass
        return
    state.live[w] -= 1
    if k % STREAMS < 2 and state.spill[w] > 0:
        state.spill[w] -= 1
    for axis in range(4):
        state.particles[w, k, axis] = F(0.0)


@wp.func
def _move(state: Flight, w: int, k: int, t: F):
    gravity = wp.vec3d(F(0.0), F(0.0), -_G)
    delta = t * (state.velocity[w, k] + F(0.5) * t * gravity)
    for c in range(3):
        state.particles[w, k, c] += delta[c]
    state.velocity[w, k] += t * gravity


@wp.func
def resolve(
    state: Flight,
    height: wp.array3d(dtype=float),
    compaction: wp.array3d(dtype=float),
    dx: F,
    dt: F,
    kg: F,
    change: wp.array(dtype=F),
    w: int,
    layers: int,
):
    """Integrate uniform deposition from contact to step end by midpoint quadrature."""
    n = state.count[w]
    state.count[w] = 0
    if n != state.live[w]:
        state.error[w] = 1
        return
    for j in range(n):
        state.layers[w, state.hits[w, j]] = 0
        state.credit[w, state.hits[w, j]] = F(0.0)
    g = wp.vec3d(F(0.0), F(0.0), -_G)
    clock = F(0.0)
    while n > 0 and state.error[w] == 0:
        at = dt
        low = F(wp.inf)
        index = state.particles.shape[1]
        selected = state.particles.shape[1]
        for j in range(n):
            k = state.hits[w, j]
            x = wp.vec3d(
                state.particles[w, k, 0], state.particles[w, k, 1], state.particles[w, k, 2]
            )
            v = state.velocity[w, k]
            m = state.particles[w, k, 3]
            if not wp.isfinite(x) or not wp.isfinite(v) or not wp.isfinite(m) or m <= F(0.0):
                state.error[w] = 1
                return
            left = state.layers[w, k]
            if left == 0:
                p = x + clock * (v + F(0.5) * clock * g)
                delay, flag = contact(height, w, p, v + clock * g, dx, dt - clock, True)
                if flag > 0:
                    state.error[w] = flag
                    return
                if flag == 0:
                    continue
                t = wp.clamp(clock + delay, clock, dt)
                z = x[2] + t * (v[2] - F(0.5) * t * _G)
            else:
                start = state.began[w, k]
                t = start + (dt - start) * (F(layers - left) + F(0.5)) / F(layers)
                z = x[2]
            if t < at or (t == at and (z < low or (z == low and k < selected))):
                at = t
                low = z
                index = j
                selected = k
        if index == state.particles.shape[1]:
            for j in range(n):
                _move(state, w, state.hits[w, j], dt)
            break
        clock = at
        parts = state.layers[w, selected]
        if parts == 0:
            _move(state, w, selected, at)
            state.began[w, selected] = at
            state.layers[w, selected] = layers
        else:
            _deposit(state, w, selected, height, compaction, dx, kg, change, parts)
            state.layers[w, selected] -= 1
            if parts == 1:
                n -= 1
                state.hits[w, index] = state.hits[w, n]
    state.launch[w].spill_end = 0
    if state.live[w] == 0:
        state.airborne[w] = F(0.0)


@wp.func
def settle(
    state: Flight,
    height: wp.array3d(dtype=float),
    dx: F,
    kg_per_m: F,
    compaction: wp.array3d(dtype=float),
    bed_change: wp.array(dtype=wp.float64),
    w: int,
):
    """Land what reached the ground in this step, in slot order."""
    count = state.count[w]
    state.count[w] = 0
    if state.error[w] != 0:
        return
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
        _deposit(state, w, state.hits[w, i], height, compaction, dx, kg_per_m, bed_change, 1)
        if state.error[w] != 0:
            return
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
    settle(state, height, dx, kg_per_m, compaction, bed_change, wp.tid())


@wp.kernel
def clear(mask: wp.array(dtype=wp.bool), state: Flight):
    w, k = wp.tid()
    if mask[w]:
        for axis in range(4):
            state.particles[w, k, axis] = F(0.0)
        state.credit[w, k] = F(0.0)
        state.velocity[w, k] = wp.vec3d()
        state.outward[w, k] = wp.vec2()
        if k == 0:
            state.launch[w] = Launch()
            state.airborne[w] = F(0.0)
            state.required_work[w] = F(0.0)
            state.phase[w] = F(0.0)
            state.cursor[w] = 0
            state.spill[w] = 0
            state.live[w] = 0
            state.count[w] = 0
            state.error[w] = 0
