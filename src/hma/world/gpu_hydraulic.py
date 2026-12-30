"""One pressure circuit per world. Geometry and oil use double precision for swept volumes."""

import math

import warp as wp

from hma.machine import cylinders as pins
from hma.world import articulation, drive, hydraulic, pumps, transmission
from hma.world.lanes import LANES as LANES
from hma.world.lanes import any_lane, keep, kept, rounded, wait

wp.set_module_options({"enable_backward": False, "max_unroll": 1})

F = wp.float64
Six = wp.types.vector(6, F)
Ports = wp.types.vector(12, F)
SPEED = wp.constant(wp.vec4d(*articulation._SPEED))
ACCEL = wp.constant(wp.vec4d(*articulation._ACCELERATION))
DAMPING = wp.constant(wp.vec4d(*articulation._VISCOUS_DAMPING))
LOAD_LIMIT = wp.constant(wp.vec4d(*hydraulic.LOAD_LIMIT))
LOAD_FILTER = wp.constant(F(hydraulic.LOAD_FILTER))
TRAVEL_GAIN = wp.constant(F(hydraulic.TRAVEL_GAIN))
BRAKE_GAIN = wp.constant(F(hydraulic.BRAKE_GAIN))
BRAKE_TIME = wp.constant(F(hydraulic.BRAKE_TIME))
BRAKE_LIMIT = wp.constant(F(hydraulic.BRAKE_LIMIT))
BRAKE_REVERSE = wp.constant(F(hydraulic.BRAKE_REVERSE))
BELT = wp.constant(F(drive.SPEED))
RADIUS = wp.constant(F(drive.RADIUS))
ROLLERS = drive.ROLLERS
SCALE = wp.constant(Ports(*transmission._PORT_SCALE.ravel()))
LIMIT = wp.constant(Six(*transmission.LIMIT.ravel()))
COMPLIANCE = wp.constant(Six(*hydraulic.COMPLIANCE.ravel()))
INLET = wp.constant(Six(*hydraulic.INLET.ravel()))
RESPONSE = wp.constant(F(hydraulic.RESPONSE))
RELIEF = wp.constant(F(pumps.RELIEF))
MARGIN = wp.constant(F(pumps.MARGIN))
AUXILIARY = wp.constant(F(pumps.AUXILIARY))
EFFICIENCY = wp.constant(F(pumps.EFFICIENCY))
MAX_FLOW = wp.constant(F(pumps.MAX_FLOW))

BOOM = wp.constant(wp.vec2d(*pins.BOOM_PIVOT))
ARM = wp.constant(wp.vec2d(*pins.ARM_PIVOT))
BUCKET = wp.constant(wp.vec2d(*pins.BUCKET_PIVOT))
FOOT = wp.constant(wp.vec2d(*pins.xz("boom_foot")))
BOOM_ROD = wp.constant(wp.vec2d(*pins.xz("boom_rod")))
ARM_HEAD = wp.constant(wp.vec2d(*pins.xz("arm_head")))
ARM_ROD = wp.constant(wp.vec2d(*pins.xz("arm_rod")))
BUCKET_HEAD = wp.constant(wp.vec2d(*pins.xz("bucket_head")))
SIDE = wp.constant(wp.vec2d(*pins.xz("side_link")))
PIN = wp.constant(wp.vec2d(*pins.xz("link_pin")))
TURN = wp.constant(F(pins.BOOM_TURN))
SIDE_SQ = wp.constant(F(pins.SIDE_LINK**2))
LINK_SQ = wp.constant(F(pins.H_LINK**2))


@wp.struct
class Observer:
    ready: bool
    speed: wp.vec4d
    torque: wp.vec4d
    compensation: wp.vec4d
    brake: wp.vec2d


@wp.struct
class Sample:
    pressure: Ports
    command: Ports
    request: Ports
    flow: Ports
    bypass: Ports
    return_flow: Ports
    relief: Ports
    makeup: Ports
    rail: F
    shaft: F
    limited: F
    stored: F
    loss: F
    work: F
    residual: F
    volume_error: F


PRESSURE, COMMAND, REQUEST, FLOW, BYPASS, RETURN, RELIEVED, MAKEUP = range(0, 96, 12)
RAIL, SHAFT, LIMITED, STORED, LOSS, WORK, RESIDUAL, VOLUME = range(96, 104)


def exact_rate(dt):
    """1 / dt when multiplying by it rounds like dividing by dt, otherwise zero."""
    return 1.0 / dt if math.frexp(dt)[0] == 0.5 else 0.0


@wp.func
def _perp(a: wp.vec2d):
    return wp.vec2d(-a[1], a[0])


@wp.func
def _pin(pivot: wp.vec2d, q: F, point: wp.vec2d):
    arm = wp.cos(q) * point - wp.sin(q) * _perp(point)
    return pivot + arm, -_perp(arm)


@wp.func
def _cylinder(j: int, q: F):
    if j == 1:
        x, dx = _pin(BOOM, TURN + q, BOOM_ROD)
        rel = x - FOOT
    elif j == 2:
        x, dx = _pin(ARM, q, ARM_ROD)
        rel = x - ARM_HEAD
    else:
        a, da = _pin(BUCKET, q, PIN)
        ab = a - SIDE
        d = wp.length(ab)
        along = (SIDE_SQ - LINK_SQ + d * d) / (F(2.0) * d)
        height = wp.sqrt(SIDE_SQ - along * along)
        cb = (along * ab + height * _perp(ab)) / d
        ca = cb - ab
        dx = _perp(cb) * (wp.dot(ca, da) / wp.dot(_perp(cb), ca))
        rel = SIDE + cb - BUCKET_HEAD
    length = wp.length(rel)
    return length, wp.dot(rel, dx) / length


@wp.func
def _coordinate(x: wp.array2d[float], w: int, offset: int, j: int):
    if j < 4:
        return F(x[w, offset + j])
    total = F(0.0)
    for i in range(ROLLERS):
        total += F(x[w, offset + 4 + (j - 4) * ROLLERS + i])
    return total / F(ROLLERS)


@wp.func
def _geometry(q: wp.array2d[float], w: int, j: int):
    angle = _coordinate(q, w, 7, j)
    if j > 0 and j < 4:
        return _cylinder(j, angle)
    return angle, F(1.0)


@wp.func
def _known(q: wp.array2d[float], w: int, j: int, known: wp.array2d[wp.vec3d]):
    """The geometry of a joint, worked out again only when its angle has changed."""
    if j == 0 or j > 3:
        return _geometry(q, w, j)
    angle = F(q[w, 7 + j])
    kept = known[w, j]
    if kept[0] == angle:
        return kept[1], kept[2]
    return _cylinder(j, angle)


@wp.kernel
def initialize(
    key: wp.array[int],
    q: wp.array2d[float],
    bias: wp.array2d[float],
    oil: wp.array[Sample],
    history: wp.array[Observer],
    v: wp.array2d[float],
    before: wp.array2d[float],
):
    w = wp.tid()
    if key[w] < 0:
        return
    s = Sample()
    for j in range(4):
        length, slope = _geometry(q, w, j)
        for k in range(2):
            i = 2 * j + k
            p = wp.clamp(F(bias[w, 6 + j]) / (SCALE[i] * slope), F(0.0), LIMIT[j])
            s.pressure[i] = p
            s.stored += F(0.5) * COMPLIANCE[j] * p * p
    oil[w] = s
    history[w] = Observer()
    for j in range(v.shape[1]):
        before[w, j] = v[w, j]


@wp.kernel
def rate_change(dt: F, v: wp.array2d[float], history: wp.array[Observer], acc: wp.array2d[float]):
    w, j = wp.tid()
    acc[w, 6 + j] = float((F(v[w, 6 + j]) - history[w].speed[j]) / dt)


@wp.kernel
def acceleration(
    cursor: wp.array[int],
    commands: wp.array3d[F],
    q: wp.array2d[float],
    v: wp.array2d[float],
    acc: wp.array2d[float],
):
    w, j = wp.tid()
    error = commands[cursor[w], w, j] - F(q[w, j + 7])
    limit = wp.min(SPEED[j], wp.sqrt(ACCEL[j] * wp.abs(error)))
    speed = wp.clamp(F(5.0) * error, -limit, limit)
    acc[w, j + 6] = float(wp.clamp(F(20.0) * (speed - F(v[w, j + 6])), -ACCEL[j], ACCEL[j]))


@wp.func
def _over(x: F, dt: F, rate: F):
    if rate > F(0.0):
        return x * rate
    return x / dt


@wp.func
def _shares(priority: int, power: F, rail: F, totals: wp.vec2d):
    capacity = wp.min(MAX_FLOW, (power - AUXILIARY) * EFFICIENCY / rail)
    first = wp.min(capacity, totals[0])
    rest = wp.min(capacity - first, totals[1])
    factors = wp.vec2d(F(1.0), F(1.0))
    if first < totals[0]:
        factors[0] = first / totals[0]
    if rest < totals[1]:
        factors[1] = rest / totals[1]
    return factors, first + rest, first < totals[0] or rest < totals[1]


@wp.func
def _asked(pressure: F, rate: F, flow: F, j: int, dt: F):
    rise = dt * wp.max(flow - rate, F(0.0)) / COMPLIANCE[j]
    return wp.min(LIMIT[j], pressure + rise) + MARGIN


@wp.func
def _sweep(
    pressure: F,
    opened: wp.bool,
    flow: F,
    return_flow: F,
    rail: F,
    j: int,
    swept: F,
    dt: F,
    rate: F,
):
    c = COMPLIANCE[j]
    limit = LIMIT[j]
    start = F(0.0) if opened else pressure
    capacity = wp.max(F(0.0), swept + c * (rail - start))
    bypass = wp.max(F(0.0), flow - _over(capacity, dt, rate))
    change = (F(0.0) if opened else swept) - (flow - return_flow - bypass) * dt
    bound = F(0.0) if change > F(0.0) else limit
    available = c * wp.abs(bound - start)
    travel = wp.abs(change)
    end = bound if travel >= available else wp.clamp(start - change / c, F(0.0), limit)
    ramp = available / travel if travel > available else F(1.0)
    mean = end + F(0.5) * (start - end) * ramp
    relief = wp.max(-change - available, F(0.0))
    makeup = wp.max(change - available, F(0.0))
    return end, mean, relief, makeup, bypass


@wp.kernel
def apply(
    dt: F,
    per_second: F,
    power: F,
    priority: int,
    cursor: wp.array[int],
    commands: wp.array3d[F],
    q: wp.array2d[float],
    v: wp.array2d[float],
    last: wp.array2d[float],
    bias: wp.array2d[float],
    observe: bool,
    history: wp.array[Observer],
    measured_inertia: wp.array2d[float],
    inertia: wp.array2d[float],
    oil: wp.array2d[F],
    known: wp.array2d[wp.vec3d],
    position: wp.array2d[F],
    predicted: wp.array2d[F],
    ctrl: wp.array2d[float],
):
    """One lane a port. Every lane follows the shared rail, and a vote replaces its maximum."""
    w, i = wp.tid()
    port = i < 12
    j, k = i // 2, i % 2
    pressure, rates, jac = F(0.0), F(0.0), F(0.0)
    command, request, back = F(0.0), F(0.0), F(0.0)
    if port:
        length, slope = _known(q, w, j, known)
        speed = _coordinate(v, w, 6, j)
        pressure = oil[w, PRESSURE + i]
        effort = F(0.0)
        memory, compensation = F(0.0), F(0.0)
        if commands.shape[2] == 6:
            if j < 4:
                effort = F(inertia[w, 6 + j]) + F(bias[w, 6 + j])
                if observe:
                    a = 2 * j
                    pair = SCALE[a] * oil[w, PRESSURE + a] + SCALE[a + 1] * oil[w, PRESSURE + a + 1]
                    measured = slope * pair
                    compensation = history[w].compensation[j]
                    if history[w].ready:
                        nominal = F(measured_inertia[w, 6 + j]) + F(bias[w, 6 + j])
                        nominal += DAMPING[j] * speed
                        residual = F(0.5) * (history[w].torque[j] + measured) - nominal
                        bounded = wp.clamp(residual, -LOAD_LIMIT[j], LOAD_LIMIT[j])
                        gain = F(1.0) - wp.exp(-dt / LOAD_FILTER)
                        compensation += gain * (bounded - compensation)
                    effort += compensation
                    memory = measured
            else:
                target = wp.clamp(commands[cursor[w], w, j], -BELT, BELT)
                brake = F(0.0)
                if target == F(0.0):
                    damping = -BRAKE_GAIN * speed
                    limit = wp.max(F(0.0), BRAKE_LIMIT - wp.abs(damping))
                    brake = F(history[w].brake[j - 4])
                    if brake * damping < F(0.0) and wp.abs(damping) > BRAKE_REVERSE:
                        brake = F(0.0)
                    effort = damping + brake
                    brake = wp.clamp(brake + dt / BRAKE_TIME * damping, -limit, limit)
                else:
                    effort = TRAVEL_GAIN * (target / RADIUS - speed)
                memory = brake
        keep(i, memory)
        keep(12 + i, compensation)
        jac = slope * SCALE[i]
        ahead = slope * (F(2.0) * speed - _coordinate(last, w, 6, j))
        rates = SCALE[i] * ahead
        if commands.shape[2] == 6:
            command = wp.clamp(effort / jac, F(0.0), LIMIT[j])
        else:
            command = commands[cursor[w], w, i]
        meter = rates + (command - pressure) * COMPLIANCE[j] / RESPONSE
        request = wp.clamp(meter, F(0.0), INLET[j]) if command > F(0.0) else F(0.0)
        back = wp.max(-meter, F(0.0)) if command > F(0.0) else F(0.0)
        if k == 0:
            position[w, j] = length
            predicted[w, j] = ahead
    wait()
    if port and k == 0 and commands.shape[2] == 6:
        if j > 3:
            history[w].brake[j - 4] = kept(i)
        elif observe:
            history[w].speed[j] = _coordinate(v, w, 6, j)
            history[w].torque[j] = kept(i)
            history[w].compensation[j] = kept(12 + i)
    wait()
    if port:
        need = _asked(pressure, rates, request, j, dt) if request > F(0.0) else F(0.0)
        keep(i, request)
        keep(12 + i, need)
    wait()
    rail = F(0.0)
    totals = wp.vec2d()
    for n in range(12):
        group = 0 if (priority & (1 << n)) != 0 else 1
        totals[group] += kept(n)
        if kept(n) > F(0.0):
            rail = wp.max(rail, kept(12 + n))
    rail = wp.min(rail, RELIEF)
    group = 0 if (priority & (1 << i)) != 0 else 1
    factor, total, limited = F(0.0), F(0.0), False
    if rail != F(0.0):
        factors, total, limited = _shares(priority, power, rail, totals)
        factor = factors[group]
    wait()
    if limited:
        if port:
            keep(12 + i, _asked(pressure, rates, rounded(request, factor), j, dt))
        wait()
        low = F(0.0)
        for n in range(12):
            if kept(n) > F(0.0):
                low = wp.max(low, kept(12 + n))
        low = wp.min(low, RELIEF)
        while rail - low > F(100.0):
            trial = (rail + low) * F(0.5)
            factors, amount, cut = _shares(priority, power, trial, totals)
            above = request > F(0.0)
            if above:
                above = _asked(pressure, rates, rounded(request, factors[group]), j, dt) > trial
            if any_lane(above):
                low = trial
            else:
                rail = trial
                factor = factors[group]
                total = amount
                limited = cut
    if port:
        flow = rounded(request, factor)
        opened = command == F(0.0)
        swept = rates * dt
        end, mean, relief, makeup, bypass = _sweep(
            pressure, opened, flow, back, rail, j, swept, dt, per_second
        )
        keep(i, mean)
        keep(12 + i, jac)
        oil[w, COMMAND + i] = command
        oil[w, REQUEST + i] = request
        oil[w, FLOW + i] = flow
        oil[w, RETURN + i] = back
    wait()
    if i < 4 + 2 * ROLLERS:
        j = i if i < 4 else 4 + (i - 4) // ROLLERS
        torque = F(0.0)
        for n in range(2 * j, 2 * j + 2):
            torque += kept(n) * kept(12 + n)
        ctrl[w, i] = float(torque) if i < 4 else float(torque / F(ROLLERS))
    if i == 0:
        oil[w, RAIL] = rail
        oil[w, SHAFT] = AUXILIARY + rail * total / EFFICIENCY
        oil[w, LIMITED] = F(limited)
        if commands.shape[2] == 6:
            history[w].ready = observe
        else:
            history[w] = Observer()
        cursor[w] = cursor[w] + 1


@wp.kernel
def settle(
    dt: F,
    per_second: F,
    position: wp.array2d[F],
    predicted: wp.array2d[F],
    known: wp.array2d[wp.vec3d],
    before: wp.array2d[float],
    q: wp.array2d[float],
    v: wp.array2d[float],
    ctrl: wp.array2d[float],
    oil: wp.array2d[F],
    lag: wp.array[F],
    overflow: wp.array[int],
):
    """One lane a port, then one lane a sum, each adding its ports in order."""
    w, i = wp.tid()
    if i < 12:
        j = i // 2
        length, slope = _geometry(q, w, j)
        if i % 2 == 0 and j > 0 and j < 4:
            known[w, j] = wp.vec3d(F(q[w, 7 + j]), length, slope)
        c = COMPLIANCE[j]
        old = oil[w, PRESSURE + i]
        flow, back, rail = oil[w, FLOW + i], F(oil[w, RETURN + i]), oil[w, RAIL]
        opened = oil[w, COMMAND + i] == F(0.0)
        swept = SCALE[i] * (length - position[w, j])
        end, mean, relief, makeup, bypass = _sweep(
            old, opened, flow, back, rail, j, swept, dt, per_second
        )
        _, expected, _, _, _ = _sweep(
            old, opened, flow, back, rail, j, SCALE[i] * predicted[w, j] * dt, dt, per_second
        )
        drain = old if opened else F(0.0)
        free = swept if opened else F(0.0)
        lost = mean * (back - (flow - bypass)) + _over(
            F(0.5) * c * drain * drain + LIMIT[j] * relief, dt, per_second
        )
        back += _over(wp.max(-free, F(0.0)) + c * drain, dt, per_second)
        makeup = _over(makeup + wp.max(free, F(0.0)), dt, per_second)
        relief = _over(relief, dt, per_second)
        net = flow - bypass + makeup - back - relief
        gap = wp.abs(net * dt - swept - c * (end - old))
        keep(i, expected - mean)
        keep(14 + i, swept)
        keep(28 + i, lost)
        keep(42 + i, F(1.0))
        keep(56 + i, F(0.5) * c * end)
        keep(70 + i, end)
        keep(84 + i, gap)
        keep(98 + i, F(1.0))
        oil[w, BYPASS + i] = bypass
        oil[w, RETURN + i] = back
        oil[w, MAKEUP + i] = makeup
        oil[w, RELIEVED + i] = relief
        oil[w, PRESSURE + i] = end
    if i < 14:
        keep(112 + i, F(ctrl[w, i]))
        keep(126 + i, F(q[w, i + 7]) - F(before[w, i + 7]))
    wait()
    total = F(0.0)
    if i < 5:
        if i == 1:
            total = F(oil[w, SHAFT])
        for n in range(14 if i == 4 else 12):
            total += kept(28 * i + n) * kept(28 * i + 14 + n)
    wait()
    if i < 5:
        keep(i, total)
    wait()
    failed = i < 21 and not wp.isfinite(q[w, wp.min(i, 20)])
    failed = failed or (i < 20 and not wp.isfinite(v[w, wp.min(i, 19)]))
    if i == 0:
        loss, stored, work = kept(1), kept(2), kept(4)
        residual = (oil[w, SHAFT] - loss) * dt - work - (stored - oil[w, STORED])
        oil[w, LOSS] = loss
        oil[w, STORED] = stored
        oil[w, WORK] = work
        oil[w, RESIDUAL] = residual
        oil[w, VOLUME] = kept(3)
        lag[w] = kept(0)
        failed = failed or not (wp.isfinite(residual) and wp.isfinite(kept(3)))
    if any_lane(failed) and i == 0:
        overflow[w] = overflow[w] | (1 << 30)
