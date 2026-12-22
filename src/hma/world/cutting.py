"""Swept ZX120 lip on a two-metre bed. Each column stores stratified heights and their mean.
Pour radii in eighths of the width are 1 ± inner and 3 ± outer, mirrored about the centre.
The inner and outer phase derivatives weight uniform flux with exact variance per release."""

import math

import numpy as np
import warp as wp

from hma.machine.kinematics import BUCKET_LENGTH
from hma.world import flight
from hma.world.balance import PAYLOAD_CENTRE
from hma.world.material import SAND

wp.set_module_options({"enable_backward": False})

F = wp.float64
_TIP = wp.vec3(0.0, 0.0, BUCKET_LENGTH)
_CENTRE = wp.vec3(*PAYLOAD_CENTRE)
_WIDTH = 0.85
_PHASE_STEP = wp.constant(wp.float64((math.sqrt(5.0) - 1.0) / 2.0))
_TOOTH = 0.13
_G = 9.81
_TIE = 2e-6
_SIDE = 4
_SAMPLES = _SIDE**2
_TILE = 16
_LANES = 64


@wp.struct
class _Soil:
    density: float
    passive_weight: float
    passive_cohesion: float
    yield_pressure: float
    hardening: float
    capacity: float
    friction: float
    hold_force: float


@wp.func
def _surface(local: float, mean: float, top: float):
    if top < mean:
        return top + (local - mean) * ((top + 2.0) / (mean + 2.0))
    return local + (top - mean)


@wp.func
def _entering(sweep: wp.vec3, span: wp.vec3, mouth: wp.vec3):
    forward = wp.cross(mouth, span)[2] * wp.cross(sweep, span)[2]
    return forward > 0.0 and wp.dot(sweep, mouth) > 0.0


@wp.func
def _sample(point: wp.vec3, dx: float, k: int):
    row = (k % _SIDE) * _SIDE + _SIDE - 1 - k // _SIDE
    scale = dx / float(_SAMPLES)
    mid = 0.5 * float(_SAMPLES - 1)
    return point + scale * wp.vec3(float(k) - mid, float(row) - mid, 0.0)


@wp.struct
class _Advance:
    start: wp.transform
    direction: wp.vec3
    work: float
    reserved: wp.float64


@wp.struct
class _Lip:
    span: wp.vec3
    mouth: wp.vec3
    load_z: float
    spill_z: float


@wp.struct
class _Sweep:
    cut: wp.float64
    scoop: wp.float64
    spill: wp.vec2d
    extra: wp.vec2d
    samples: int
    last_sample: float
    reach: float
    coverage: float


@wp.struct
class _Plan:
    active: int
    do_sweep: int
    do_strip: int
    do_commit: int
    swept: int
    has_previous: int
    moving: int
    local: int
    aligned: int
    has_prior_work: int
    origin: wp.vec3
    edge: wp.vec3
    old_edge: wp.vec3
    old_span: wp.vec3
    lip: _Lip
    start: wp.transform
    ahead: wp.vec3
    travel: wp.vec3
    path: wp.vec3
    normal: wp.vec3
    speed: wp.vec3
    horizontal_len: float
    step: float
    area: float
    credit: float
    reserved: wp.float64
    available: wp.float64
    slide: float
    room: wp.float64
    centre: wp.vec3
    outlet: wp.vec3
    opening: wp.vec3
    cutter: wp.vec3


@wp.func
def _rise(sweep: _Sweep, room: wp.float64, scale: wp.float64):
    share = scale
    if sweep.scoop * scale > room:
        share = room / sweep.scoop
    return scale * sweep.spill + share * sweep.extra


@wp.func
def _sweep_bounds(
    n: int,
    dx: float,
    previous: wp.transform,
    edge: wp.vec3,
    span: wp.vec3,
):
    old_edge = wp.transform_point(previous, _TIP)
    old_span = wp.transform_vector(previous, wp.vec3(0.0, 1.0, 0.0))
    before = old_span * (0.5 * _WIDTH)
    after = span * (0.5 * _WIDTH)
    lo = wp.min(old_edge - wp.abs(before), edge - wp.abs(after))
    hi = wp.max(old_edge + wp.abs(before), edge + wp.abs(after))
    first = wp.max(wp.vec3(), lo / dx + wp.vec3(0.5 * float(n)))
    last = wp.min(wp.vec3(float(n)), hi / dx + wp.vec3(0.5 * float(n) + 1.0))
    return wp.vec4i(int(first[0]), int(last[0]), int(first[1]), int(last[1])), lo[2]


@wp.func
def _sweep_probe(
    height: wp.array3d(dtype=float),
    compaction: wp.array3d(dtype=float),
    stratified: wp.array3d(dtype=int),
    error: wp.array(dtype=int),
    w: int,
    lane: int,
    lanes: int,
    dx: float,
    previous: wp.transform,
    edge: wp.vec3,
    span: wp.vec3,
):
    n = height.shape[1]
    box, min_z = _sweep_bounds(n, dx, previous, edge, span)
    i0, i1, j0, j1 = box[0], box[1], box[2], box[3]
    rows = wp.max(0, i1 - i0)
    cols = wp.max(0, j1 - j0)
    total_cells = rows * cols
    limit = min_z - _TIE
    hit = wp.int32(0)
    for idx in range(lane, total_cells, lanes):
        i = i0 + idx // cols
        j = j0 + idx % cols
        top = height[w, i, j]
        shortening = compaction[w, i, j]
        if not wp.isfinite(top) or not wp.isfinite(shortening) or shortening < 0.0:
            wp.atomic_max(error, w, 1)
            continue
        if top > -2.0 and (top > limit or stratified[w, i // _TILE, j // _TILE] != 0):
            hit = 1
    return hit


@wp.func
def _sweep_partial(
    height: wp.array3d(dtype=float),
    compaction: wp.array3d(dtype=float),
    subcells: wp.array4d(dtype=float),
    stratified: wp.array3d(dtype=int),
    error: wp.array(dtype=int),
    w: int,
    lane: int,
    lanes: int,
    dx: float,
    previous: wp.transform,
    edge: wp.vec3,
    lip: _Lip,
    commit: bool,
    cut_kg: wp.array3d(dtype=wp.float64),
    kg_per_m: wp.float64,
):
    span = lip.span
    old_edge = wp.transform_point(previous, _TIP)
    old_span = wp.transform_vector(previous, wp.vec3(0.0, 1.0, 0.0))
    n = height.shape[1]
    box, min_z = _sweep_bounds(n, dx, previous, edge, span)
    i0, i1, j0, j1 = box[0], box[1], box[2], box[3]
    rows = wp.max(0, i1 - i0)
    cols = wp.max(0, j1 - j0)
    total_cells = rows * cols
    result = _Sweep()
    reach = wp.float32(0.0)
    last_sample = wp.float32(0.0)
    limit = min_z - _TIE
    for idx in range(lane, total_cells, lanes):
        i = i0 + idx // cols
        j = j0 + idx % cols
        top = height[w, i, j]
        shortening = compaction[w, i, j]
        if not wp.isfinite(top) or not wp.isfinite(shortening) or shortening < 0.0:
            wp.atomic_max(error, w, 1)
            continue
        if top <= -2.0:
            continue
        x = (float(i) + 0.5 - 0.5 * float(n)) * dx
        y = (float(j) + 0.5 - 0.5 * float(n)) * dx
        point = wp.vec3(x, y, 0.0)
        a = wp.cross(point - old_edge, old_span)[2]
        b = wp.cross(point - edge, span)[2]
        if wp.min(a, b) > dx or wp.max(a, b) < -dx:
            continue
        is_strat = stratified[w, i // _TILE, j // _TILE] != 0
        if not is_strat and not commit and top <= limit:
            for k in range(_SAMPLES):
                sample = _sample(point, dx, k)
                start = wp.cross(sample - old_edge, old_span)[2]
                end = wp.cross(sample - edge, span)[2]
                if (start > _TIE) == (end > _TIE):
                    continue
                t = wp.clamp(start / (start - end), 0.0, 1.0)
                centre = wp.lerp(old_edge, edge, t)
                across = wp.lerp(old_span, span, t)
                horizontal = wp.vec3(across[0], across[1], 0.0)
                norm = wp.max(wp.length_sq(horizontal), 1e-8)
                offset = wp.dot(sample - centre, horizontal) / norm
                if offset < -0.5 * _WIDTH - _TIE or offset >= 0.5 * _WIDTH - _TIE:
                    continue
                result.samples += 1
                last_sample = wp.max(last_sample, t)
            continue
        mean = subcells[w, i, j, _SAMPLES] if is_strat else top
        depth = wp.float64(0.0)
        scoop = wp.float64(0.0)
        total = wp.float64(0.0)
        spill = wp.vec2d()
        extra = wp.vec2d()
        for k in range(_SAMPLES):
            if is_strat:
                local = subcells[w, i, j, k]
                if top != mean:
                    local = _surface(local, mean, top)
                    if commit:
                        subcells[w, i, j, k] = local
            else:
                local = top
                if commit:
                    subcells[w, i, j, k] = top
            total += wp.float64(local)
            sample = _sample(point, dx, k)
            start = wp.cross(sample - old_edge, old_span)[2]
            end = wp.cross(sample - edge, span)[2]
            if (start > _TIE) == (end > _TIE):
                continue
            t = wp.clamp(start / (start - end), 0.0, 1.0)
            centre = wp.lerp(old_edge, edge, t)
            across = wp.lerp(old_span, span, t)
            horizontal = wp.vec3(across[0], across[1], 0.0)
            norm = wp.max(wp.length_sq(horizontal), 1e-8)
            offset = wp.dot(sample - centre, horizontal) / norm
            if offset < -0.5 * _WIDTH - _TIE or offset >= 0.5 * _WIDTH - _TIE:
                continue
            result.samples += 1
            last_sample = wp.max(last_sample, t)
            floor = wp.max(-2.0, centre[2] + offset * across[2])
            if top - floor > _TIE:
                reach = wp.max(reach, t)
            if local <= floor:
                continue
            if commit:
                subcells[w, i, j, k] = floor
            delta = wp.float64(local) - wp.float64(floor)
            depth += delta
            source = 0.5 * (local + floor)
            rise = wp.max(0.0, lip.spill_z - source)
            moment = wp.vec2d(delta, delta * wp.float64(offset))
            spill += moment * wp.float64(rise)
            sweep = edge - old_edge + offset * (span - old_span)
            if _entering(sweep, across, lip.mouth):
                scoop += delta
                extra += moment * wp.float64(wp.max(0.0, lip.load_z - source) - rise)
        if commit:
            subcells[w, i, j, _SAMPLES] = top
            if not is_strat:
                stratified[w, i // _TILE, j // _TILE] = 1
        if depth == wp.float64(0.0):
            continue
        level = wp.clamp(float((total - depth) / wp.float64(_SAMPLES)), -2.0, top)
        left = shortening * ((level + 2.0) / (top + 2.0))
        if commit:
            height[w, i, j] = level
            subcells[w, i, j, _SAMPLES] = level
            compaction[w, i, j] = left
        amount = wp.float64(top) - wp.float64(level)
        amount += wp.float64(shortening) - wp.float64(left)
        if commit and cut_kg:
            cut_kg[w, i, j] += amount * kg_per_m
        result.cut += amount
        result.scoop += amount * (scoop / depth)
        result.spill += spill * (amount / depth)
        result.extra += extra * (amount / depth)
    result.last_sample = last_sample
    result.reach = reach
    return result


@wp.func
def _pour(
    state: flight.Flight,
    w: int,
    opening: wp.vec3d,
    width: wp.vec3d,
    speed: wp.vec3d,
    omega: wp.vec3d,
    mass: F,
):
    t = state.phase[w] + _PHASE_STEP
    t -= wp.floor(t)
    state.phase[w] = t
    residual = (t * t * t - t) / F(12.0)
    shift = F(2.0) * residual / (F(1.0) + wp.sqrt(F(1.0) - t * residual))
    inner = t + shift
    outer = t - shift
    low = F(1.0) + inner * inner
    high = F(9.0) + outer * outer
    fraction = (high - F(16.0) / F(3.0)) / (high - low)
    radii = wp.vec4d(F(1.0) - inner, F(1.0) + inner, F(3.0) - outer, F(3.0) + outer)
    for pair in range(4):
        share = fraction if pair < 2 else F(1.0) - fraction
        packet = mass * share / F(4.0)
        arm = width * (radii[pair] / F(8.0))
        change = wp.cross(omega, arm)
        lane = 2 + 2 * pair
        flight.emit(state, w, lane, opening - arm, speed - change, packet, wp.vec3())
        flight.emit(state, w, lane + 1, opening + arm, speed + change, packet, wp.vec3())


@wp.kernel
def _cut_prep(
    pose: wp.array2d(dtype=wp.transform),
    velocity: wp.array2d(dtype=wp.spatial_vector),
    inventory: wp.array2d(dtype=wp.float64),
    previous: wp.array(dtype=wp.transform),
    advance: wp.array(dtype=_Advance),
    cell: wp.float64,
    dt: float,
    kg_per_m: wp.float64,
    soil: _Soil,
    state: flight.Flight,
    plans: wp.array(dtype=_Plan),
    actual_hit: wp.array(dtype=int),
    strip_hit: wp.array(dtype=int),
):
    w = wp.tid()
    dx = float(cell)
    state.launch[w] = flight.Launch()
    actual_hit[w] = 0
    strip_hit[w] = 0
    plan = _Plan()
    if state.error[w] != 0:
        plans[w] = plan
        return
    bucket = pose[w, 1]
    edge = wp.transform_point(bucket, _TIP)
    span = wp.transform_vector(bucket, wp.vec3(0.0, 1.0, 0.0))
    mouth = wp.transform_vector(bucket, wp.vec3(1.0, 0.0, 0.0))
    origin = wp.transform_get_translation(bucket)
    twist = velocity[w, 1]
    if not wp.isfinite(edge) or not wp.isfinite(twist) or not wp.isfinite(state.airborne[w]):
        state.error[w] = 1
        plans[w] = plan
        return
    plan.active = 1
    plan.origin = origin
    plan.edge = edge
    centre = wp.transform_vector(bucket, _CENTRE)
    outlet = wp.transform_vector(bucket, _TIP - _CENTRE)
    opening = edge
    through_mouth = mouth[2] < wp.normalize(outlet)[2]
    if through_mouth:
        outlet = -_CENTRE[0] * mouth
        opening = origin + centre + outlet
    down = -wp.normalize(outlet)[2]
    carried = inventory[w, 1]
    slope = wp.sqrt(wp.max(0.0, 1.0 - down * down))
    slide = _G * (down - soil.friction * slope)
    if not through_mouth and soil.hold_force > 0.0:
        mass = wp.max(1.0e-6, float(carried))
        area_fraction = wp.pow(mass / soil.capacity, 2.0 / 3.0)
        slide -= slope * soil.hold_force * area_fraction / mass
    room = wp.float64(soil.capacity) - carried
    has_previous = wp.length_sq(wp.transform_get_rotation(previous[w])) > 0.0
    cutter = wp.transform_point(bucket, wp.vec3(-0.05, 0.0, 1.07))
    old_edge = wp.transform_point(previous[w], _TIP)
    old_span = wp.transform_vector(previous[w], wp.vec3(0.0, 1.0, 0.0))
    travel = edge - old_edge
    rotation = 0.5 * _WIDTH * wp.length(span - old_span)
    motion = wp.length(travel) + rotation
    prior = advance[w]
    local = prior.work > 0.0 and motion < dx / float(_SAMPLES)
    held = wp.length_sq(twist) == 0.0 or wp.abs(wp.cross(travel, span)[2]) + rotation <= _TIE
    swept = motion > _TIE and not (local and held)

    lip = _Lip()
    lip.span = span
    lip.mouth = mouth
    lip.load_z = origin[2] + centre[2]
    lip.spill_z = cutter[2]
    plan.lip = lip
    plan.centre = centre
    plan.outlet = outlet
    plan.opening = opening
    plan.cutter = cutter
    plan.slide = slide
    plan.room = room
    plan.has_previous = 1 if has_previous else 0
    plan.swept = 1 if swept else 0
    plan.old_edge = old_edge
    plan.old_span = old_span
    plan.travel = travel
    plan.local = 1 if local else 0
    plan.has_prior_work = 1 if prior.work > 0.0 else 0

    if has_previous and swept:
        plan.do_sweep = 1
        available = room / kg_per_m if slide <= 0.0 else wp.float64(0.0)
        horizontal = wp.vec3(span[1], -span[0], 0.0)
        normal = wp.normalize(horizontal)
        direction = wp.sign(wp.dot(normal, travel)) * normal
        speed = wp.spatial_bottom(twist) + wp.cross(wp.spatial_top(twist), edge - origin)
        step = wp.dot(speed, direction) * dt
        moving = step > 0.0 and wp.dot(travel, direction) > 0.0
        path = wp.normalize(travel)
        start = previous[w]
        credit = wp.float32(0.0)
        reserved = wp.float64(0.0)
        aligned = wp.dot(prior.direction, path) > 0.99 and wp.dot(prior.direction, direction) > 0.0
        pending_travel = old_edge - wp.transform_point(prior.start, _TIP)
        resuming = prior.work > 0.0 and wp.dot(pending_travel, direction) > 0.0
        if moving and (local or ((aligned or resuming) and wp.length(travel) < dx)):
            start = prior.start
            credit = prior.work
            reserved = wp.min(prior.reserved, available)
        plan.available = available
        plan.normal = normal
        plan.speed = speed
        plan.horizontal_len = wp.length(horizontal)
        plan.step = step
        plan.moving = 1 if moving else 0
        plan.path = path
        plan.start = start
        plan.credit = credit
        plan.reserved = reserved
        plan.aligned = 1 if aligned else 0
        plan.area = _WIDTH * wp.length(horizontal) * step
        if moving and step <= dx + _TIE:
            plan.do_strip = 1
            plan.ahead = old_edge + dx * direction
    plans[w] = plan


@wp.kernel
def _cut_probe(
    height: wp.array3d(dtype=float),
    compaction: wp.array3d(dtype=float),
    stratified: wp.array3d(dtype=int),
    previous: wp.array(dtype=wp.transform),
    dx: float,
    state: flight.Flight,
    plans: wp.array(dtype=_Plan),
    actual_hit: wp.array(dtype=int),
    strip_hit: wp.array(dtype=int),
    lanes: int,
):
    w, lane = wp.tid()
    plan = plans[w]
    if plan.active == 0 or plan.do_sweep == 0:
        return
    if _sweep_probe(
        height,
        compaction,
        stratified,
        state.error,
        w,
        lane,
        lanes,
        dx,
        plan.start,
        plan.edge,
        plan.lip.span,
    ) != 0:
        actual_hit[w] = 1
    if plan.do_strip != 0:
        if _sweep_probe(
            height,
            compaction,
            stratified,
            state.error,
            w,
            lane,
            lanes,
            dx,
            previous[w],
            plan.ahead,
            plan.lip.span,
        ) != 0:
            strip_hit[w] = 1


@wp.kernel
def _cut_par(
    height: wp.array3d(dtype=float),
    compaction: wp.array3d(dtype=float),
    subcells: wp.array4d(dtype=float),
    stratified: wp.array3d(dtype=int),
    velocity: wp.array2d(dtype=wp.spatial_vector),
    previous: wp.array(dtype=wp.transform),
    dx: float,
    soil: _Soil,
    state: flight.Flight,
    plans: wp.array(dtype=_Plan),
    actual_hit: wp.array(dtype=int),
    strip_hit: wp.array(dtype=int),
    cut_kg: wp.array3d(dtype=wp.float64),
    kg_per_m: wp.float64,
    res_partial: wp.array2d(dtype=wp.spatial_vector),
    actual_partial: wp.array2d(dtype=_Sweep),
    strip_partial: wp.array2d(dtype=_Sweep),
    sweep_lanes: int,
):
    w, lane = wp.tid()
    plan = plans[w]
    if plan.active == 0:
        return
    if lane < 17:
        n = height.shape[1]
        samples = 17
        width = _WIDTH / float(samples)
        span = plan.lip.span
        horizontal = wp.vec3(span[1], -span[0], 0.0)
        normal = wp.normalize(horizontal)
        projected_width = width * wp.length(horizontal)
        offset = (float(lane) + 0.5) * width - 0.5 * _WIDTH
        point = plan.edge + offset * span
        r = point - plan.origin
        twist = velocity[w, 1]
        speed = wp.spatial_bottom(twist) + wp.cross(wp.spatial_top(twist), r)
        across = wp.dot(speed, normal)
        direction = normal * wp.sign(across)
        drag_axis = -normal * wp.clamp(across / 0.01, -1.0, 1.0)
        for sample in range(1, 3):
            res_partial[w, 2 * lane + sample - 1] = wp.spatial_vector()
            ahead = point + (_TOOTH * (float(sample) - 0.5) / 2.0) * direction
            x = int(wp.floor((ahead[0] / dx + 0.5 * float(n)) * float(_SIDE)))
            y = int(wp.floor((ahead[1] / dx + 0.5 * float(n)) * float(_SIDE)))
            if x < 0 or x >= n * _SIDE or y < 0 or y >= n * _SIDE:
                continue
            i, j = x // _SIDE, y // _SIDE
            top = height[w, i, j]
            shortening = compaction[w, i, j]
            if not wp.isfinite(top) or not wp.isfinite(shortening) or shortening < 0.0:
                wp.atomic_max(state.error, w, 1)
                continue
            if top <= -2.0:
                continue
            if stratified[w, i // _TILE, j // _TILE] != 0:
                index = (x % _SIDE) * _SIDE + y % _SIDE
                surface = _surface(subcells[w, i, j, index], subcells[w, i, j, _SAMPLES], top)
            else:
                surface = top
            floor = wp.max(-2.0, point[2])
            depth = wp.max(0.0, surface - floor)
            if depth <= 0.0:
                continue
            strain = shortening / (top + 2.0)
            area = depth * projected_width
            pressure = 0.5 * soil.passive_weight * (1.0 + strain) * depth
            pressure += soil.passive_cohesion
            pressure += strain * (soil.yield_pressure + 0.5 * soil.hardening * shortening)
            drag = 0.5 * area * pressure * drag_axis
            res_partial[w, 2 * lane + sample - 1] = wp.spatial_vector(wp.cross(r, drag), drag)

    if lane < sweep_lanes:
        if plan.do_sweep != 0 and (actual_hit[w] != 0 or plan.has_prior_work != 0):
            actual_partial[w, lane] = _sweep_partial(
                height,
                compaction,
                subcells,
                stratified,
                state.error,
                w,
                lane,
                sweep_lanes,
                dx,
                plan.start,
                plan.edge,
                plan.lip,
                False,
                cut_kg,
                kg_per_m,
            )
        if plan.do_strip != 0 and (strip_hit[w] != 0 or plan.has_prior_work != 0):
            strip_partial[w, lane] = _sweep_partial(
                height,
                compaction,
                subcells,
                stratified,
                state.error,
                w,
                lane,
                sweep_lanes,
                dx,
                previous[w],
                plan.ahead,
                plan.lip,
                False,
                cut_kg,
                kg_per_m,
            )


@wp.func
def _reduce_sweep(arr: wp.array2d(dtype=_Sweep), w: int, lanes: int):
    out = _Sweep()
    reach = wp.float32(0.0)
    last_sample = wp.float32(0.0)
    for lane in range(lanes):
        s = arr[w, lane]
        out.cut += s.cut
        out.scoop += s.scoop
        out.spill += s.spill
        out.extra += s.extra
        out.samples += s.samples
        reach = wp.max(reach, s.reach)
        last_sample = wp.max(last_sample, s.last_sample)
    out.coverage = wp.max(1.0 / float(_SAMPLES), 1.0 - (last_sample - reach))
    return out


@wp.kernel
def _cut_finish(
    height: wp.array3d(dtype=float),
    pose: wp.array2d(dtype=wp.transform),
    velocity: wp.array2d(dtype=wp.spatial_vector),
    wrench: wp.array2d(dtype=wp.spatial_vector),
    inventory: wp.array2d(dtype=wp.float64),
    previous: wp.array(dtype=wp.transform),
    advance: wp.array(dtype=_Advance),
    cell: wp.float64,
    dt: float,
    kg_per_m: wp.float64,
    soil: _Soil,
    state: flight.Flight,
    plans: wp.array(dtype=_Plan),
    actual_hit: wp.array(dtype=int),
    strip_hit: wp.array(dtype=int),
    res_partial: wp.array2d(dtype=wp.spatial_vector),
    actual_partial: wp.array2d(dtype=_Sweep),
    strip_partial: wp.array2d(dtype=_Sweep),
    lanes: int,
):
    w = wp.tid()
    plan = plans[w]
    if plan.active == 0:
        return
    dx = float(cell)
    bucket = pose[w, 1]
    twist = velocity[w, 1]
    contact = wp.spatial_vector()
    for lane in range(34):
        contact += res_partial[w, lane]
    cut = wp.float64(0.0)
    scoop = wp.float64(0.0)
    span = plan.lip.span
    mouth = plan.lip.mouth

    if plan.do_sweep != 0:
        run_actual = actual_hit[w] != 0 or plan.has_prior_work != 0
        actual = _reduce_sweep(actual_partial, w, lanes) if run_actual else _Sweep()
        rise = _rise(actual, plan.available, wp.float64(1.0))
        cost = float(kg_per_m * rise[0]) * _G
        forecast = wp.float32(0.0)
        offset = wp.float32(0.0)
        reserved = plan.reserved
        if plan.do_strip != 0 and (strip_hit[w] != 0 or plan.has_prior_work != 0):
            strip = _reduce_sweep(strip_partial, w, lanes)
            if strip.samples > 0:
                sampled = float(strip.samples) * dx * dx * strip.coverage / float(_SAMPLES)
                scale = wp.float64(plan.area / sampled)
                space = plan.available if _entering(plan.travel, span, mouth) else wp.float64(0.0)
                reserved = wp.min(space, reserved)
                prediction = _rise(strip, space - reserved, scale)
                reserved = wp.min(space, reserved + strip.scoop * scale)
                if prediction[0] > wp.float64(0.0):
                    forecast = float(kg_per_m * prediction[0]) * _G
                    offset = float(prediction[1] / prediction[0])
        passive = wp.max(0.0, -wp.dot(contact, twist) * dt)
        credit = plan.credit
        due = wp.max(0.0, cost - credit - passive)
        charge = wp.max(forecast, due)
        if due > forecast:
            offset = float(rise[1] / rise[0])
            pending = wp.length(plan.edge - wp.transform_point(plan.start, _TIP))
            if plan.moving != 0 and pending < dx - _TIE:
                uniform = cost * plan.area * float(_SAMPLES) / (float(actual.samples) * dx * dx)
                charge = wp.min(due, wp.max(forecast, uniform))
                if due - charge < 1e-5 * due:
                    charge = due
        advance[w] = _Advance()
        if charge < due:
            advance[w].start = plan.start
        else:
            if actual.cut > wp.float64(0.0):
                plan.do_commit = 1
                cut = actual.cut
                scoop = actual.scoop
            credit -= cost
            advance[w].start = bucket
        if plan.moving != 0 and (charge > 0.0 or (plan.local != 0 and plan.aligned == 0)):
            advance[w].direction = plan.path
            limit = charge * dx / plan.step
            if plan.local != 0 and plan.aligned == 0:
                limit = wp.max(credit, limit)
            advance[w].work = wp.clamp(credit + charge, 0.0, limit)
            advance[w].reserved = wp.max(wp.float64(0.0), reserved - scoop)
        if charge > 0.0:
            normal = plan.normal
            r = plan.edge + offset * span - plan.origin
            axis = wp.cross(span, normal)
            turn = wp.dot(wp.spatial_top(twist), axis) * dt
            distance = wp.dot(plan.speed, normal) * dt + offset * turn
            if distance == 0.0 and turn == 0.0:
                distance = wp.dot(plan.travel, normal)
                turn = wp.dot(span - plan.old_span, normal)
                distance += offset * turn
            variance = wp.max(0.0, 0.25 * _WIDTH * _WIDTH - offset * offset) / 3.0
            norm = distance * distance + variance * turn * turn
            if norm > 0.0:
                lift = (-charge / norm) * normal
                moment = wp.cross(r, lift) * distance + wp.cross(span, lift) * (variance * turn)
                contact += wp.spatial_vector(moment, lift * distance)
    plans[w].do_commit = plan.do_commit
    if plan.has_previous == 0 or plan.swept != 0:
        previous[w] = bucket

    carried = inventory[w, 1]
    slide = plan.slide
    dumped = wp.float64(0.0)
    width = wp.float64(_WIDTH) * wp.vec3d(span)
    if slide > 0.0:
        scoop = wp.float64(0.0)
    if slide > 0.0 and carried > wp.float64(0.0):
        omega = wp.spatial_top(twist)
        centre_speed = wp.spatial_bottom(twist) + wp.cross(omega, plan.centre)
        change = wp.cross(omega, plan.outlet)
        kinetic = wp.dot(centre_speed + 0.5 * change, change)
        slide = wp.max(0.0, slide + wp.min(0.0, kinetic) / wp.length(plan.outlet))
        left = wp.vec3d(plan.opening) - wp.float64(0.5) * width
        _, obstruction = flight.contact(height, w, left, width, cell, wp.float64(1.0), False)
        if obstruction != 0:
            slide = 0.0
            if obstruction > 0:
                state.error[w] = obstruction
        flow = soil.capacity * wp.sqrt(0.5 * slide / wp.length(plan.outlet))
        dumped = wp.min(carried, wp.float64(flow * dt))
    captured = wp.min(kg_per_m * scoop, plan.room)
    spill = cut * kg_per_m - captured
    carried += captured - dumped
    if spill > wp.float64(0.0):
        for lane in range(2):
            outward = (float(lane) * 2.0 - 1.0) * span
            point = plan.cutter + 0.485 * outward
            speed = wp.spatial_bottom(twist) + wp.cross(wp.spatial_top(twist), point - plan.origin)
            half = spill / wp.float64(2.0)
            flight.emit(state, w, lane, wp.vec3d(point), wp.vec3d(speed), half, outward)
    if dumped > wp.float64(0.0):
        exit_speed = wp.sqrt(2.0 * slide * wp.length(plan.outlet))
        speed = wp.spatial_bottom(twist) + wp.cross(wp.spatial_top(twist), plan.opening - plan.origin)
        speed += exit_speed * wp.normalize(plan.outlet)
        spin = wp.vec3d(wp.spatial_top(twist))
        _pour(state, w, wp.vec3d(plan.opening), width, wp.vec3d(speed), spin, dumped)
    if spill + dumped > wp.float64(0.0):
        state.cursor[w] = (state.cursor[w] + flight.STREAMS) % state.particles.shape[1]
    inventory[w, 0] += cut * kg_per_m
    inventory[w, 1] = carried
    inventory[w, 2] += spill
    inventory[w, 3] += dumped
    for i in range(4):
        if not wp.isfinite(inventory[w, i]) or inventory[w, i] < wp.float64(0.0):
            state.error[w] = 1
    weight = wp.vec3(0.0, 0.0, -_G * float(carried))
    wrench[w, 1] = contact + wp.spatial_vector(wp.cross(plan.centre, weight), weight)


@wp.kernel
def _cut_commit(
    height: wp.array3d(dtype=float),
    compaction: wp.array3d(dtype=float),
    subcells: wp.array4d(dtype=float),
    stratified: wp.array3d(dtype=int),
    dx: float,
    state: flight.Flight,
    plans: wp.array(dtype=_Plan),
    cut_kg: wp.array3d(dtype=wp.float64),
    kg_per_m: wp.float64,
    lanes: int,
):
    w, lane = wp.tid()
    plan = plans[w]
    if plan.do_commit == 0:
        return
    _sweep_partial(
        height,
        compaction,
        subcells,
        stratified,
        state.error,
        w,
        lane,
        lanes,
        dx,
        plan.start,
        plan.edge,
        plan.lip,
        True,
        cut_kg,
        kg_per_m,
    )


@wp.kernel
def _clear_subcells(
    mask: wp.array(dtype=wp.bool),
    stratified: wp.array3d(dtype=int),
    subcells: wp.array4d(dtype=float),
    cut_kg: wp.array3d(dtype=wp.float64),
):
    w, ti, tj = wp.tid()
    if not mask[w] or stratified[w, ti, tj] == 0:
        return
    stratified[w, ti, tj] = 0
    n = subcells.shape[1]
    i0 = ti * _TILE
    i1 = wp.min(i0 + _TILE, n)
    j0 = tj * _TILE
    j1 = wp.min(j0 + _TILE, n)
    for i in range(i0, i1):
        for j in range(j0, j1):
            for k in range(_SAMPLES + 1):
                subcells[w, i, j, k] = 0.0
            if cut_kg:
                cut_kg[w, i, j] = wp.float64(0.0)


@wp.kernel
def _spill_work(
    state: flight.Flight,
    pose: wp.array2d(dtype=wp.transform),
    velocity: wp.array2d(dtype=wp.spatial_vector),
    wrench: wp.array2d(dtype=wp.spatial_vector),
    dt: float,
):
    w = wp.tid()
    cost = state.launch[w].spill_work
    if cost > wp.float64(0.0):
        arm = wp.transform_vector(pose[w, 1], _TIP)
        twist = velocity[w, 1]
        speed = wp.spatial_bottom(twist) + wp.cross(wp.spatial_top(twist), arm)
        if wp.length_sq(speed) > 0.0:
            force = (-float(cost) / (dt * wp.length_sq(speed))) * speed
            wrench[w, 1] += wp.spatial_vector(wp.cross(arm, force), force)
            state.required_work[w] -= cost
        else:
            state.error[w] = 4


@wp.kernel
def _reset(
    mask: wp.array(dtype=wp.bool),
    inventory: wp.array2d(dtype=wp.float64),
    previous: wp.array(dtype=wp.transform),
    advance: wp.array(dtype=_Advance),
):
    w = wp.tid()
    if mask[w]:
        for i in range(4):
            inventory[w, i] = wp.float64(0.0)
        previous[w] = wp.transform(wp.vec3(), wp.quat(0.0, 0.0, 0.0, 0.0))
        advance[w] = _Advance()


class Cutting:
    """Inventory in kg stores cumulative cut, live load, cumulative spill and cumulative dump."""

    def __init__(self, count, dx, dt, device, soil=SAND):
        if not math.isfinite(dt) or dt <= 0 or not math.isfinite(dx) or dx <= 0:
            raise ValueError("Expected positive finite cell size and time step")
        self.count = count
        self.dx = dx
        self.dt = dt
        self._kg_per_m = wp.float64(soil.density * dx**2)
        self._soil = _Soil()
        self._soil.density = soil.density
        self._soil.passive_weight = soil.passive * soil.density * _G
        self._soil.passive_cohesion = 2 * math.sqrt(soil.passive) * soil.cohesion
        self._soil.yield_pressure = soil.yield_pressure
        self._soil.hardening = soil.hardening
        self._soil.capacity = soil.capacity
        self._soil.friction = soil.friction
        length = math.dist(_TIP, _CENTRE)
        contact = _WIDTH * length
        section = 0.5 * (soil.capacity / soil.density) / length
        self._soil.hold_force = soil.adhesion * contact + soil.cohesion * section
        self.device = wp.get_device(device)
        self.inventory = wp.zeros((count, 4), dtype=wp.float64, device=self.device)
        self._previous = wp.zeros(count, dtype=wp.transform, device=self.device)
        self._advance = wp.zeros(count, dtype=_Advance, device=self.device)
        n = round(20 / dx)
        nt = (n + _TILE - 1) // _TILE
        self._subcells = wp.zeros((count, n, n, _SAMPLES + 1), dtype=float, device=self.device)
        self._stratified = wp.zeros((count, nt, nt), dtype=int, device=self.device)
        self._is_cuda = self.device.is_cuda
        self._lanes = _LANES if self._is_cuda else 17
        self._sweep_lanes = _LANES if self._is_cuda else 1
        self._plans = wp.empty(count, dtype=_Plan, device=self.device)
        self._actual_hit = wp.zeros(count, dtype=int, device=self.device)
        self._strip_hit = wp.zeros(count, dtype=int, device=self.device)
        self._res_partial = wp.empty((count, 34), dtype=wp.spatial_vector, device=self.device)
        self._actual_partial = wp.empty((count, self._sweep_lanes), dtype=_Sweep, device=self.device)
        self._strip_partial = wp.empty((count, self._sweep_lanes), dtype=_Sweep, device=self.device)
        self.cut_kg = None

        self._flight = flight.allocate(count, dt, self.device)
        self.airborne = self._flight.airborne
        self.particles = self._flight.particles

    def record_cuts(self, enabled):
        self.cut_kg = (
            wp.zeros(self._subcells.shape[:3], dtype=wp.float64, device=self.device)
            if enabled
            else None
        )

    def apply(self, height, compaction, pose, velocity, wrench):
        n = height.shape[1]
        if height.shape != (self.count, n, n) or compaction.shape != height.shape:
            raise ValueError("Expected matching square soil grids per world")
        if n > self._subcells.shape[1]:
            raise ValueError("Soil grid exceeds the 20 m bed")
        wp.launch(
            _cut_prep,
            dim=self.count,
            inputs=[
                pose,
                velocity,
                self.inventory,
                self._previous,
                self._advance,
                wp.float64(self.dx),
                self.dt,
                self._kg_per_m,
                self._soil,
                self._flight,
                self._plans,
                self._actual_hit,
                self._strip_hit,
            ],
            device=self.device,
        )
        wp.launch(
            _cut_probe,
            dim=(self.count, self._sweep_lanes),
            inputs=[
                height,
                compaction,
                self._stratified,
                self._previous,
                self.dx,
                self._flight,
                self._plans,
                self._actual_hit,
                self._strip_hit,
                self._sweep_lanes,
            ],
            device=self.device,
        )
        wp.launch(
            _cut_par,
            dim=(self.count, self._lanes),
            inputs=[
                height,
                compaction,
                self._subcells,
                self._stratified,
                velocity,
                self._previous,
                self.dx,
                self._soil,
                self._flight,
                self._plans,
                self._actual_hit,
                self._strip_hit,
                self.cut_kg,
                self._kg_per_m,
                self._res_partial,
                self._actual_partial,
                self._strip_partial,
                self._sweep_lanes,
            ],
            device=self.device,
        )
        wp.launch(
            _cut_finish,
            dim=self.count,
            inputs=[
                height,
                pose,
                velocity,
                wrench,
                self.inventory,
                self._previous,
                self._advance,
                wp.float64(self.dx),
                self.dt,
                self._kg_per_m,
                self._soil,
                self._flight,
                self._plans,
                self._actual_hit,
                self._strip_hit,
                self._res_partial,
                self._actual_partial,
                self._strip_partial,
                self._sweep_lanes,
            ],
            device=self.device,
        )
        wp.launch(
            _cut_commit,
            dim=(self.count, self._sweep_lanes),
            inputs=[
                height,
                compaction,
                self._subcells,
                self._stratified,
                self.dx,
                self._flight,
                self._plans,
                self.cut_kg,
                self._kg_per_m,
                self._sweep_lanes,
            ],
            device=self.device,
        )

        args = [self._flight, height, wp.float64(self.dx)]
        if self._is_cuda:
            packets = self.particles.shape[:2]
            wp.launch(flight.advance, packets, [*args, wp.float64(self.dt)], device=self.device)
        else:
            wp.launch(
                flight.advance_cpu, self.count, [*args, wp.float64(self.dt)], device=self.device
            )
        wp.launch(flight.land, self.count, [*args, self._kg_per_m, compaction], device=self.device)
        wp.launch(
            _spill_work,
            self.count,
            [self._flight, pose, velocity, wrench, self.dt],
            device=self.device,
        )
        if self.device.is_cpu:
            self.check()

    def check(self):
        """Check sticky packet faults at the host synchronization after CUDA graph replay."""
        errors = self._flight.error.numpy()
        if errors.any():
            reasons = (
                "",
                "invalid soil state",
                "soil packet overflow",
                "soil outside bed",
                "insufficient soil impact energy",
            )
            w = int(np.argmax(errors))
            raise RuntimeError(f"World {w}: {reasons[errors[w]]}. Discard this run.")

    def reset(self, mask):
        if mask is None:
            mask = np.ones(self.count, dtype=bool)
        if mask.shape != (self.count,) or mask.dtype != np.bool_:
            raise ValueError("Expected one boolean per world")
        selected = wp.array(mask, dtype=wp.bool, device=self.device)
        wp.launch(
            _clear_subcells,
            self._stratified.shape,
            [selected, self._stratified, self._subcells, self.cut_kg],
            device=self.device,
        )
        wp.launch(
            _reset,
            self.count,
            [selected, self.inventory, self._previous, self._advance],
            device=self.device,
        )
        packets = self.particles.shape[:2]
        wp.launch(flight.clear, packets, [selected, self._flight], device=self.device)
