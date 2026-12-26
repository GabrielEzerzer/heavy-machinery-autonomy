"""Swept ZX120 lip on a two-metre bed. Each column stores stratified heights and their mean.
Pour radii in eighths of the width are 1 ± inner and 3 ± outer, mirrored about the centre.
The inner and outer phase derivatives weight uniform flux with exact variance per release."""

import math

import numpy as np
import warp as wp

from hma.machine.kinematics import BUCKET_LENGTH
from hma.world import flight
from hma.world.balance import PAYLOAD_CENTRE
from hma.world.faults import MachineFault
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
    coverage: float


@wp.struct
class _Cell:
    amount: wp.float64
    share: wp.float64
    captured: wp.float64
    spill: wp.vec2d
    extra: wp.vec2d
    samples: int
    reach: float
    last: float
    invalid: int


@wp.struct
class _Path:
    lip: _Lip
    centre: wp.vec3
    cutter: wp.vec3
    has_previous: wp.bool
    start: wp.transform
    old_edge: wp.vec3
    old_span: wp.vec3
    ahead: wp.vec3
    travel: wp.vec3
    normal: wp.vec3
    direction: wp.vec3
    speed: wp.vec3
    step: float
    swept: wp.bool
    moving: wp.bool
    strip: wp.bool
    local: wp.bool
    aligned: wp.bool
    resumed: wp.bool


@wp.func
def _rise(sweep: _Sweep, room: wp.float64, scale: wp.float64):
    share = scale
    if sweep.scoop * scale > room:
        share = room / sweep.scoop
    return scale * sweep.spill + share * sweep.extra


@wp.func
def _resistance(
    height: wp.array3d(dtype=float),
    compaction: wp.array3d(dtype=float),
    subcells: wp.array4d(dtype=float),
    soil: _Soil,
    error: wp.array(dtype=int),
    w: int,
    dx: float,
    origin: wp.vec3,
    edge: wp.vec3,
    span: wp.vec3,
    twist: wp.spatial_vector,
):
    n = height.shape[1]
    samples = 17
    width = _WIDTH / float(samples)
    horizontal = wp.vec3(span[1], -span[0], 0.0)
    normal = wp.normalize(horizontal)
    projected_width = width * wp.length(horizontal)
    force = wp.vec3()
    torque = wp.vec3()
    for k in range(samples):
        offset = (float(k) + 0.5) * width - 0.5 * _WIDTH
        point = edge + offset * span
        r = point - origin
        speed = wp.spatial_bottom(twist) + wp.cross(wp.spatial_top(twist), r)
        across = wp.dot(speed, normal)
        direction = normal * wp.sign(across)
        drag_axis = -normal * wp.clamp(across / 0.01, -1.0, 1.0)
        for sample in range(1, 3):
            ahead = point + (_TOOTH * (float(sample) - 0.5) / 2.0) * direction
            x = int(wp.floor((ahead[0] / dx + 0.5 * float(n)) * float(_SIDE)))
            y = int(wp.floor((ahead[1] / dx + 0.5 * float(n)) * float(_SIDE)))
            if x < 0 or x >= n * _SIDE or y < 0 or y >= n * _SIDE:
                continue
            i, j = x // _SIDE, y // _SIDE
            top = height[w, i, j]
            shortening = compaction[w, i, j]
            if not wp.isfinite(top) or not wp.isfinite(shortening) or shortening < 0.0:
                error[w] = 1
                continue
            if top <= -2.0:
                continue
            index = (x % _SIDE) * _SIDE + y % _SIDE
            surface = _surface(subcells[w, i, j, index], subcells[w, i, j, _SAMPLES], top)
            floor = wp.max(-2.0, point[2])
            depth = wp.max(0.0, surface - floor)
            strain = shortening / (top + 2.0)
            area = depth * projected_width
            pressure = 0.5 * soil.passive_weight * (1.0 + strain) * depth
            pressure += soil.passive_cohesion
            pressure += strain * (soil.yield_pressure + 0.5 * soil.hardening * shortening)
            drag = 0.5 * area * pressure * drag_axis
            force += drag
            torque += wp.cross(r, drag)
    return wp.spatial_vector(torque, force)


@wp.func
def _box(previous: wp.transform, edge: wp.vec3, span: wp.vec3, dx: float, n: int):
    old_edge = wp.transform_point(previous, _TIP)
    before = wp.transform_vector(previous, wp.vec3(0.0, 1.0, 0.0)) * (0.5 * _WIDTH)
    after = span * (0.5 * _WIDTH)
    lo = wp.min(old_edge - wp.abs(before), edge - wp.abs(after))
    hi = wp.max(old_edge + wp.abs(before), edge + wp.abs(after))
    first = wp.max(wp.vec3(), lo / dx + wp.vec3(0.5 * float(n)))
    last = wp.min(wp.vec3(float(n)), hi / dx + wp.vec3(0.5 * float(n) + 1.0))
    row, col = int(first[0]), int(first[1])
    return wp.vec4i(row, col, wp.max(0, int(last[0]) - row), wp.max(0, int(last[1]) - col))


@wp.func
def _cell(
    height: wp.array3d(dtype=float),
    compaction: wp.array3d(dtype=float),
    subcells: wp.array4d(dtype=float),
    w: int,
    i: int,
    j: int,
    dx: float,
    previous: wp.transform,
    edge: wp.vec3,
    lip: _Lip,
    commit: bool,
    cut_kg: wp.array3d(dtype=wp.float64),
    kg_per_m: wp.float64,
    uneven: wp.array(dtype=float),
):
    out = _Cell()
    span = lip.span
    old_edge = wp.transform_point(previous, _TIP)
    old_span = wp.transform_vector(previous, wp.vec3(0.0, 1.0, 0.0))
    n = height.shape[1]
    x = (float(i) + 0.5 - 0.5 * float(n)) * dx
    y = (float(j) + 0.5 - 0.5 * float(n)) * dx
    top = height[w, i, j]
    mean = subcells[w, i, j, _SAMPLES]
    shortening = compaction[w, i, j]
    if not wp.isfinite(top) or not wp.isfinite(shortening) or shortening < 0.0:
        out.invalid = 1
        return out
    if top <= -2.0:
        return out
    point = wp.vec3(x, y, 0.0)
    a = wp.cross(point - old_edge, old_span)[2]
    b = wp.cross(point - edge, span)[2]
    if wp.min(a, b) > dx or wp.max(a, b) < -dx:
        return out
    depth = wp.float64(0.0)
    scoop = wp.float64(0.0)
    total = wp.float64(0.0)
    peak = wp.float32(-2.0)
    spill = wp.vec2d()
    extra = wp.vec2d()
    for k in range(subcells.shape[3] - 1):
        local = subcells[w, i, j, k]
        if top != mean:
            local = _surface(local, mean, top)
            if commit:
                subcells[w, i, j, k] = local
        total += wp.float64(local)
        peak = wp.max(peak, local)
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
        out.samples += 1
        out.last = wp.max(out.last, t)
        floor = wp.max(-2.0, centre[2] + offset * across[2])
        if top - floor > _TIE:
            out.reach = wp.max(out.reach, t)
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
    if depth == wp.float64(0.0):
        return out
    level = wp.clamp(float((total - depth) / wp.float64(_SAMPLES)), -2.0, top)
    left = shortening * ((level + 2.0) / (top + 2.0))
    if commit:
        height[w, i, j] = level
        subcells[w, i, j, _SAMPLES] = level
        compaction[w, i, j] = left
        uneven[w] = wp.max(uneven[w], peak - level)
    amount = wp.float64(top) - wp.float64(level)
    amount += wp.float64(shortening) - wp.float64(left)
    if commit and cut_kg:
        cut_kg[w, i, j] += amount * kg_per_m
    out.amount = amount
    out.share = amount / depth
    out.captured = scoop / depth
    out.spill = spill
    out.extra = extra
    return out


@wp.func
def _sweep(
    height: wp.array3d(dtype=float),
    compaction: wp.array3d(dtype=float),
    subcells: wp.array4d(dtype=float),
    error: wp.array(dtype=int),
    w: int,
    dx: float,
    previous: wp.transform,
    edge: wp.vec3,
    lip: _Lip,
    commit: bool,
    cut_kg: wp.array3d(dtype=wp.float64),
    kg_per_m: wp.float64,
    uneven: wp.array(dtype=float),
    cells: wp.array3d(dtype=_Cell),
    pass_id: int,
):
    box = _box(previous, edge, lip.span, dx, height.shape[1])
    total = box[2] * box[3]
    ready = not commit and total <= cells.shape[2]
    result = _Sweep()
    reach = wp.float32(0.0)
    last = wp.float32(0.0)
    for k in range(total):
        if ready:
            cell = cells[w, pass_id, k]
        else:
            i, j = box[0] + k // box[3], box[1] + k % box[3]
            cell = _cell(
                height,
                compaction,
                subcells,
                w,
                i,
                j,
                dx,
                previous,
                edge,
                lip,
                commit,
                cut_kg,
                kg_per_m,
                uneven,
            )
        if cell.invalid != 0:
            error[w] = 1
        result.samples += cell.samples
        last = wp.max(last, cell.last)
        reach = wp.max(reach, cell.reach)
        if cell.amount != wp.float64(0.0):
            result.cut += cell.amount
            result.scoop += cell.amount * cell.captured
            result.spill += cell.spill * cell.share
            result.extra += cell.extra * cell.share
    result.coverage = wp.max(1.0 / float(_SAMPLES), 1.0 - (last - reach))
    return result


@wp.kernel
def _aim(
    pose: wp.array2d(dtype=wp.transform),
    velocity: wp.array2d(dtype=wp.spatial_vector),
    placed: wp.array(dtype=wp.transform),
    advance: wp.array(dtype=_Advance),
    dx: float,
    dt: float,
    busy: wp.array(dtype=int),
    paths: wp.array(dtype=_Path),
):
    w = wp.tid()
    path = _Path()
    bucket, twist = pose[w, 1], velocity[w, 1]
    previous, prior = placed[w], advance[w]
    edge = wp.transform_point(bucket, _TIP)
    span = wp.transform_vector(bucket, wp.vec3(0.0, 1.0, 0.0))
    mouth = wp.transform_vector(bucket, wp.vec3(1.0, 0.0, 0.0))
    origin = wp.transform_get_translation(bucket)
    path.centre = wp.transform_vector(bucket, _CENTRE)
    path.cutter = wp.transform_point(bucket, wp.vec3(-0.05, 0.0, 1.07))
    path.lip.span = span
    path.lip.mouth = mouth
    path.lip.load_z = origin[2] + path.centre[2]
    path.lip.spill_z = path.cutter[2]
    path.has_previous = wp.length_sq(wp.transform_get_rotation(previous)) > 0.0
    path.old_edge = wp.transform_point(previous, _TIP)
    path.old_span = wp.transform_vector(previous, wp.vec3(0.0, 1.0, 0.0))
    path.travel = edge - path.old_edge
    rotation = 0.5 * _WIDTH * wp.length(span - path.old_span)
    motion = wp.length(path.travel) + rotation
    if busy[w] == 0:
        if not path.has_previous or motion > _TIE:
            placed[w] = bucket
        if path.has_previous and motion > _TIE:
            advance[w] = _Advance()
            advance[w].start = bucket
        paths[w] = _Path()
        return
    path.local = prior.work > 0.0 and motion < dx / float(_SAMPLES)
    across = wp.abs(wp.cross(path.travel, span)[2]) + rotation
    held = wp.length_sq(twist) == 0.0 or across <= _TIE
    path.swept = motion > _TIE and not (path.local and held)
    path.start = previous
    path.normal = wp.normalize(wp.vec3(span[1], -span[0], 0.0))
    forward = wp.sign(wp.dot(path.normal, path.travel)) * path.normal
    path.speed = wp.spatial_bottom(twist) + wp.cross(wp.spatial_top(twist), edge - origin)
    path.step = wp.dot(path.speed, forward) * dt
    path.moving = path.step > 0.0 and wp.dot(path.travel, forward) > 0.0
    path.direction = wp.normalize(path.travel)
    path.aligned = (
        wp.dot(prior.direction, path.direction) > 0.99 and wp.dot(prior.direction, forward) > 0.0
    )
    pending = path.old_edge - wp.transform_point(prior.start, _TIP)
    resuming = prior.work > 0.0 and wp.dot(pending, forward) > 0.0
    near = wp.length(path.travel) < dx
    if path.moving and (path.local or ((path.aligned or resuming) and near)):
        path.start = prior.start
        path.resumed = True
    path.strip = path.moving and path.step <= dx + _TIE
    path.ahead = path.old_edge + dx * forward
    paths[w] = path


@wp.kernel
def _measure(
    height: wp.array3d(dtype=float),
    compaction: wp.array3d(dtype=float),
    subcells: wp.array4d(dtype=float),
    pose: wp.array2d(dtype=wp.transform),
    previous: wp.array(dtype=wp.transform),
    dx: float,
    cut_kg: wp.array3d(dtype=wp.float64),
    kg_per_m: wp.float64,
    uneven: wp.array(dtype=float),
    paths: wp.array(dtype=_Path),
    cells: wp.array3d(dtype=_Cell),
):
    w, pass_id, k = wp.tid()
    path = paths[w]
    if not path.has_previous or not path.swept or (pass_id == 1 and not path.strip):
        return
    lip = path.lip
    start = wp.where(pass_id == 1, previous[w], path.start)
    end = wp.where(pass_id == 1, path.ahead, wp.transform_point(pose[w, 1], _TIP))
    box = _box(start, end, lip.span, dx, height.shape[1])
    if k < box[2] * box[3] and box[2] * box[3] <= cells.shape[2]:
        i, j = box[0] + k // box[3], box[1] + k % box[3]
        cells[w, pass_id, k] = _cell(
            height,
            compaction,
            subcells,
            w,
            i,
            j,
            dx,
            start,
            end,
            lip,
            False,
            cut_kg,
            kg_per_m,
            uneven,
        )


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
def _cut(
    height: wp.array3d(dtype=float),
    compaction: wp.array3d(dtype=float),
    subcells: wp.array4d(dtype=float),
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
    cut_kg: wp.array3d(dtype=wp.float64),
    busy: wp.array(dtype=int),
    uneven: wp.array(dtype=float),
    paths: wp.array(dtype=_Path),
    cells: wp.array3d(dtype=_Cell),
    bed_change: wp.array(dtype=wp.float64),
):
    w = wp.tid()
    if busy[w] == 0:
        return
    dx = float(cell)
    state.launch[w] = flight.Launch()
    if state.error[w] != 0:
        return
    bucket = pose[w, 1]
    edge = wp.transform_point(bucket, _TIP)
    span = wp.transform_vector(bucket, wp.vec3(0.0, 1.0, 0.0))
    mouth = wp.transform_vector(bucket, wp.vec3(1.0, 0.0, 0.0))
    origin = wp.transform_get_translation(bucket)
    twist = velocity[w, 1]
    if not wp.isfinite(edge) or not wp.isfinite(twist) or not wp.isfinite(state.airborne[w]):
        state.error[w] = 1
        return
    path = paths[w]
    tip_speed = wp.spatial_bottom(twist) + wp.cross(wp.spatial_top(twist), edge - origin)
    state.launch[w].cutter = wp.vec3d(path.cutter)
    state.launch[w].side = wp.vec3d(0.485 * span)
    state.launch[w].speed = wp.vec3d(tip_speed)
    centre = path.centre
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
    contact = _resistance(
        height, compaction, subcells, soil, state.error, w, dx, origin, edge, span, twist
    )
    cut = wp.float64(0.0)
    scoop = wp.float64(0.0)
    if path.has_previous and path.swept:
        lip = path.lip
        prior = advance[w]
        available = room / kg_per_m if slide <= 0.0 else wp.float64(0.0)
        normal, step, start = path.normal, path.step, path.start
        credit = wp.float32(0.0)
        reserved = wp.float64(0.0)
        if path.resumed:
            credit = prior.work
            reserved = wp.min(prior.reserved, available)
        actual = _sweep(
            height,
            compaction,
            subcells,
            state.error,
            w,
            dx,
            start,
            edge,
            lip,
            False,
            cut_kg,
            kg_per_m,
            uneven,
            cells,
            0,
        )
        rise = _rise(actual, available, wp.float64(1.0))
        cost = float(kg_per_m * rise[0]) * _G
        forecast = wp.float32(0.0)
        offset = wp.float32(0.0)
        area = _WIDTH * wp.length(wp.vec3(span[1], -span[0], 0.0)) * step
        if path.strip:
            strip = _sweep(
                height,
                compaction,
                subcells,
                state.error,
                w,
                dx,
                previous[w],
                path.ahead,
                lip,
                False,
                cut_kg,
                kg_per_m,
                uneven,
                cells,
                1,
            )
            if strip.samples > 0:
                sampled = float(strip.samples) * dx * dx * strip.coverage / float(_SAMPLES)
                scale = wp.float64(area / sampled)
                space = available if _entering(path.travel, span, mouth) else wp.float64(0.0)
                reserved = wp.min(space, reserved)
                prediction = _rise(strip, space - reserved, scale)
                reserved = wp.min(space, reserved + strip.scoop * scale)
                if prediction[0] > wp.float64(0.0):
                    forecast = float(kg_per_m * prediction[0]) * _G
                    offset = float(prediction[1] / prediction[0])
        passive = wp.max(0.0, -wp.dot(contact, twist) * dt)
        due = wp.max(0.0, cost - credit - passive)
        charge = wp.max(forecast, due)
        if due > forecast:
            offset = float(rise[1] / rise[0])
            pending = wp.length(edge - wp.transform_point(start, _TIP))
            if path.moving and pending < dx - _TIE:
                uniform = cost * area * float(_SAMPLES) / (float(actual.samples) * dx * dx)
                charge = wp.min(due, wp.max(forecast, uniform))
                if due - charge < 1e-5 * due:
                    charge = due
        advance[w] = _Advance()
        if charge < due:
            advance[w].start = start
        else:
            if actual.cut > wp.float64(0.0):
                removed = _sweep(
                    height,
                    compaction,
                    subcells,
                    state.error,
                    w,
                    dx,
                    start,
                    edge,
                    lip,
                    True,
                    cut_kg,
                    kg_per_m,
                    uneven,
                    cells,
                    0,
                )
                if bed_change:
                    bed_change[w] -= removed.cut
                cut = actual.cut
                scoop = actual.scoop
            credit -= cost
            advance[w].start = bucket
        if path.moving and (charge > 0.0 or (path.local and not path.aligned)):
            advance[w].direction = path.direction
            limit = charge * dx / step
            if path.local and not path.aligned:
                limit = wp.max(credit, limit)
            advance[w].work = wp.clamp(credit + charge, 0.0, limit)
            advance[w].reserved = wp.max(wp.float64(0.0), reserved - scoop)
        if charge > 0.0:
            r = edge + offset * span - origin
            axis = wp.cross(span, normal)
            turn = wp.dot(wp.spatial_top(twist), axis) * dt
            distance = wp.dot(path.speed, normal) * dt + offset * turn
            if distance == 0.0 and turn == 0.0:
                distance = wp.dot(path.travel, normal)
                turn = wp.dot(span - path.old_span, normal)
                distance += offset * turn
            variance = wp.max(0.0, 0.25 * _WIDTH * _WIDTH - offset * offset) / 3.0
            norm = distance * distance + variance * turn * turn
            if norm > 0.0:
                lift = (-charge / norm) * normal
                moment = wp.cross(r, lift) * distance + wp.cross(span, lift) * (variance * turn)
                contact += wp.spatial_vector(moment, lift * distance)
    if not path.has_previous or path.swept:
        previous[w] = bucket
    dumped = wp.float64(0.0)
    width = wp.float64(_WIDTH) * wp.vec3d(span)
    if slide > 0.0:
        scoop = wp.float64(0.0)
    if slide > 0.0 and carried > wp.float64(0.0):
        omega = wp.spatial_top(twist)
        centre_speed = wp.spatial_bottom(twist) + wp.cross(omega, centre)
        change = wp.cross(omega, outlet)
        kinetic = wp.dot(centre_speed + 0.5 * change, change)
        slide = wp.max(0.0, slide + wp.min(0.0, kinetic) / wp.length(outlet))
        left = wp.vec3d(opening) - wp.float64(0.5) * width
        _, obstruction = flight.contact(height, w, left, width, cell, wp.float64(1.0), False)
        if obstruction != 0:
            slide = 0.0
            if obstruction > 0:
                state.error[w] = obstruction
        flow = soil.capacity * wp.sqrt(0.5 * slide / wp.length(outlet))
        dumped = wp.min(carried, wp.float64(flow * dt))
    captured = wp.min(kg_per_m * scoop, room)
    spill = cut * kg_per_m - captured
    carried += captured - dumped
    if spill > wp.float64(0.0):
        for lane in range(2):
            outward = (float(lane) * 2.0 - 1.0) * span
            point = path.cutter + 0.485 * outward
            speed = wp.spatial_bottom(twist) + wp.cross(wp.spatial_top(twist), point - origin)
            half = spill / wp.float64(2.0)
            flight.emit(state, w, lane, wp.vec3d(point), wp.vec3d(speed), half, outward)
    if dumped > wp.float64(0.0):
        exit_speed = wp.sqrt(2.0 * slide * wp.length(outlet))
        speed = wp.spatial_bottom(twist) + wp.cross(wp.spatial_top(twist), opening - origin)
        speed += exit_speed * wp.normalize(outlet)
        spin = wp.vec3d(wp.spatial_top(twist))
        _pour(state, w, wp.vec3d(opening), width, wp.vec3d(speed), spin, dumped)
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
    wrench[w, 1] = contact + wp.spatial_vector(wp.cross(centre, weight), weight)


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
    uneven: wp.array(dtype=float),
):
    w = wp.tid()
    if mask[w]:
        uneven[w] = 0.0
        for i in range(4):
            inventory[w, i] = wp.float64(0.0)
        previous[w] = wp.transform(wp.vec3(), wp.quat(0.0, 0.0, 0.0, 0.0))
        advance[w] = _Advance()


@wp.kernel
def _count_packets(particles: wp.array3d(dtype=wp.float64), count: wp.array(dtype=int)):
    w, k = wp.tid()
    for axis in range(4):
        if particles[w, k, axis] != wp.float64(0.0):
            wp.atomic_add(count, w, 1)
            return


@wp.kernel
def _count_cut(cut_kg: wp.array3d(dtype=wp.float64), count: wp.array(dtype=int)):
    w, i = wp.tid()
    cells = wp.int32(0)
    for j in range(cut_kg.shape[2]):
        if cut_kg[w, i, j] != wp.float64(0.0):
            cells += 1
    if cells > 0:
        wp.atomic_add(count, w, cells)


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
        self._subcells = wp.zeros((count, n, n, _SAMPLES + 1), dtype=float, device=self.device)
        self.cut_kg = self.change = None
        self.busy = wp.ones(count, dtype=int, device=self.device)
        self.uneven = wp.zeros(count, dtype=float, device=self.device)
        self._paths = wp.zeros(count, dtype=_Path, device=self.device)
        side = math.ceil(_WIDTH / math.sqrt(2) / dx) + 4 if self.device.is_cuda else 0
        self._cells = wp.zeros((count, 2, side**2), dtype=_Cell, device=self.device)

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
        self.aim(pose, velocity)
        self.cut(height, compaction, pose, velocity, wrench)

    def aim(self, pose, velocity):
        """Follow the lip. For a site that is not busy this is all a step does."""
        args = [pose, velocity, self._previous, self._advance, self.dx, self.dt, self.busy]
        wp.launch(_aim, self.count, [*args, self._paths], device=self.device)

    def cut(self, height, compaction, pose, velocity, wrench):
        """Cut, load, spill and pour with the lip as aimed, and move the soil in the air."""
        if self.device.is_cuda:
            soil = [height, compaction, self._subcells, pose, self._previous, self.dx]
            wp.launch(
                _measure,
                self._cells.shape,
                [*soil, self.cut_kg, self._kg_per_m, self.uneven, self._paths, self._cells],
                device=self.device,
            )
        wp.launch(
            _cut,
            dim=self.count,
            inputs=[
                height,
                compaction,
                self._subcells,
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
                self.cut_kg,
                self.busy,
                self.uneven,
                self._paths,
                self._cells,
                self.change,
            ],
            device=self.device,
        )

        args = [self._flight, height, wp.float64(self.dx)]
        lanes = min(flight.LANES, self.particles.shape[1])
        moves = [*args, wp.float64(self.dt), lanes]
        wp.launch(flight.advance, (self.count, lanes), moves, device=self.device)
        args += [self._kg_per_m, compaction, self.change]
        wp.launch(flight.land, self.count, args, device=self.device)
        wp.launch(
            _spill_work,
            self.count,
            [self._flight, pose, velocity, wrench, self.dt],
            device=self.device,
        )
        if self.device.is_cpu:
            self.check()

    def _filled(self, kernel, array, dim):
        count = wp.zeros(self.count, dtype=int, device=self.device)
        wp.launch(kernel, dim, [array, count], device=self.device)
        return count.numpy()

    def packets(self):
        """Copy the slots and velocities of each world whose packet array holds any value."""
        filled = self._filled(_count_packets, self.particles, self.particles.shape[:2])
        empty = np.empty((0, 4)), np.empty((0, 3))
        return [
            (self.particles[w].numpy(), self._flight.velocity[w].numpy()) if filled[w] else empty
            for w in range(self.count)
        ]

    def take_cuts(self):
        """Copy the recorded cut of each world whose cells hold any value, then clear them."""
        filled = self._filled(_count_cut, self.cut_kg, self.cut_kg.shape[:2])
        cuts = [
            self.cut_kg[w].numpy().copy() if filled[w] else np.empty(0) for w in range(self.count)
        ]
        self.cut_kg.zero_()
        return cuts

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
            error = MachineFault if errors[w] == 3 else RuntimeError
            raise error(f"World {w}: {reasons[errors[w]]}. Discard this run.")

    def reset(self, mask):
        if mask is None:
            mask = np.ones(self.count, dtype=bool)
        if mask.shape != (self.count,) or mask.dtype != np.bool_:
            raise ValueError("Expected one boolean per world")
        for cells in (self._subcells, self.cut_kg):
            if cells is not None:
                for w in np.flatnonzero(mask).tolist():
                    cells[w].zero_()
        selected = wp.array(mask, dtype=wp.bool, device=self.device)
        wp.launch(
            _reset,
            self.count,
            [selected, self.inventory, self._previous, self._advance, self.uneven],
            device=self.device,
        )
        packets = self.particles.shape[:2]
        wp.launch(flight.clear, packets, [selected, self._flight], device=self.device)
