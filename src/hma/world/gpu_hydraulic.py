"""One pressure circuit per world. Geometry and oil use double precision for swept volumes."""

import warp as wp

from hma.machine import cylinders as pins
from hma.world import articulation, drive, hydraulic, pumps, transmission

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


@wp.kernel
def initialize(
    key: wp.array[int],
    q: wp.array2d[float],
    bias: wp.array2d[float],
    oil: wp.array[Sample],
    history: wp.array[Observer],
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
def _required(s: Sample, rates: Ports, flow: Ports, dt: F):
    rail = F(0.0)
    for i in range(12):
        if s.request[i] > F(0.0):
            rise = dt * wp.max(flow[i] - rates[i], F(0.0)) / COMPLIANCE[i // 2]
            pressure = wp.min(LIMIT[i // 2], s.pressure[i] + rise)
            rail = wp.max(rail, pressure + MARGIN)
    return wp.min(rail, RELIEF)


@wp.func
def _distribute(request: Ports, priority: int, power: F, rail: F, totals: wp.vec2d):
    capacity = wp.min(MAX_FLOW, (power - AUXILIARY) * EFFICIENCY / rail)
    first = wp.min(capacity, totals[0])
    rest = wp.min(capacity - first, totals[1])
    factors = wp.vec2d(F(1.0), F(1.0))
    if first < totals[0]:
        factors[0] = first / totals[0]
    if rest < totals[1]:
        factors[1] = rest / totals[1]
    flow = Ports()
    for i in range(12):
        flow[i] = request[i] * factors[0 if (priority & (1 << i)) != 0 else 1]
    return flow, first + rest, first < totals[0] or rest < totals[1]


@wp.func
def _allocate(s: Sample, rates: Ports, power: F, priority: int, dt: F):
    rail = _required(s, rates, s.request, dt)
    if rail == F(0.0):
        return rail, Ports(), AUXILIARY, F(0.0)
    totals = wp.vec2d()
    for i in range(12):
        group = 0 if (priority & (1 << i)) != 0 else 1
        totals[group] += s.request[i]
    flow, total, limited = _distribute(s.request, priority, power, rail, totals)
    if limited:
        low = _required(s, rates, flow, dt)
        while rail - low > F(100.0):
            trial = (rail + low) * F(0.5)
            candidate, amount, cut = _distribute(s.request, priority, power, trial, totals)
            if _required(s, rates, candidate, dt) > trial:
                low = trial
            else:
                rail = trial
                flow = candidate
                total = amount
                limited = cut
    return rail, flow, AUXILIARY + rail * total / EFFICIENCY, F(limited)


@wp.func
def _sweep(s: Sample, i: int, swept: F, dt: F):
    c = COMPLIANCE[i // 2]
    limit = LIMIT[i // 2]
    opened = s.command[i] == F(0.0)
    start = F(0.0) if opened else s.pressure[i]
    capacity = wp.max(F(0.0), swept + c * (s.rail - start))
    bypass = wp.max(F(0.0), s.flow[i] - capacity / dt)
    change = (F(0.0) if opened else swept) - (s.flow[i] - s.return_flow[i] - bypass) * dt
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
    power: F,
    priority: int,
    cursor: wp.array[int],
    commands: wp.array3d[F],
    q: wp.array2d[float],
    v: wp.array2d[float],
    bias: wp.array2d[float],
    observe: bool,
    history: wp.array[Observer],
    measured_inertia: wp.array2d[float],
    inertia: wp.array2d[float],
    oil: wp.array[Sample],
    position: wp.array[Six],
    ctrl: wp.array2d[float],
):
    w = wp.tid()
    t = cursor[w]
    s = oil[w]
    state = history[w]
    scale = SCALE
    lengths = Six()
    jac = Ports()
    rates = Ports()
    for j in range(6):
        length, slope = _geometry(q, w, j)
        lengths[j] = length
        speed = _coordinate(v, w, 6, j)
        effort = F(0.0)
        if commands.shape[2] == 6:
            if j < 4:
                effort = F(inertia[w, 6 + j]) + F(bias[w, 6 + j])
                if observe:
                    a = 2 * j
                    measured = slope * (scale[a] * s.pressure[a] + scale[a + 1] * s.pressure[a + 1])
                    if state.ready:
                        nominal = F(measured_inertia[w, 6 + j]) + F(bias[w, 6 + j])
                        nominal += DAMPING[j] * speed
                        residual = F(0.5) * (state.torque[j] + measured) - nominal
                        bounded = wp.clamp(residual, -LOAD_LIMIT[j], LOAD_LIMIT[j])
                        gain = dt / (LOAD_FILTER + dt)
                        state.compensation[j] += gain * (bounded - state.compensation[j])
                    state.speed[j] = speed
                    state.torque[j] = measured
                    effort += state.compensation[j]
            else:
                target = wp.clamp(commands[t, w, j], -BELT, BELT)
                if target == F(0.0):
                    damping = -BRAKE_GAIN * speed
                    limit = wp.max(F(0.0), BRAKE_LIMIT - wp.abs(damping))
                    brake = state.brake[j - 4]
                    if brake * damping < F(0.0) and wp.abs(damping) > BRAKE_REVERSE:
                        brake = F(0.0)
                    effort = damping + brake
                    state.brake[j - 4] = wp.clamp(brake + dt / BRAKE_TIME * damping, -limit, limit)
                else:
                    state.brake[j - 4] = F(0.0)
                    effort = TRAVEL_GAIN * (target / RADIUS - speed)
        for k in range(2):
            i = 2 * j + k
            jac[i] = slope * scale[i]
            rates[i] = jac[i] * speed
            if commands.shape[2] == 6:
                command = wp.clamp(effort / jac[i], F(0.0), LIMIT[j])
            else:
                command = commands[t, w, i]
            s.command[i] = command
            meter = rates[i] + (command - s.pressure[i]) * COMPLIANCE[j] / RESPONSE
            s.request[i] = wp.clamp(meter, F(0.0), INLET[j]) if command > F(0.0) else F(0.0)
            s.return_flow[i] = wp.max(-meter, F(0.0)) if command > F(0.0) else F(0.0)
    rail, flow, shaft, limited = _allocate(s, rates, power, priority, dt)
    s.rail = rail
    s.flow = flow
    s.shaft = shaft
    s.limited = limited
    torque = Six()
    for i in range(12):
        end, mean, relief, makeup, bypass = _sweep(s, i, rates[i] * dt, dt)
        torque[i // 2] += mean * jac[i]
    for j in range(4):
        ctrl[w, j] = float(torque[j])
    for j in range(2 * ROLLERS):
        ctrl[w, 4 + j] = float(torque[4 + j // ROLLERS] / F(ROLLERS))
    oil[w] = s
    if commands.shape[2] == 6:
        state.ready = observe
        history[w] = state
    else:
        history[w] = Observer()
    position[w] = lengths
    cursor[w] = t + 1


@wp.kernel
def settle(
    dt: F,
    position: wp.array[Six],
    before: wp.array2d[float],
    speed: wp.array2d[float],
    q: wp.array2d[float],
    v: wp.array2d[float],
    ctrl: wp.array2d[float],
    oil: wp.array[Sample],
    lag: wp.array[F],
    overflow: wp.array[int],
):
    w = wp.tid()
    s = oil[w]
    gap = F(0.0)
    previous = s.stored
    s.loss = s.shaft
    s.stored = F(0.0)
    s.volume_error = F(0.0)
    s.work = F(0.0)
    for j in range(6):
        length, slope = _geometry(q, w, j)
        start, lever = _geometry(before, w, j)
        rate = lever * _coordinate(speed, w, 6, j)
        c = COMPLIANCE[j]
        for k in range(2):
            i = 2 * j + k
            swept = SCALE[i] * (length - position[w][j])
            end, mean, relief, makeup, bypass = _sweep(s, i, swept, dt)
            _, expected, _, _, _ = _sweep(s, i, SCALE[i] * rate * dt, dt)
            gap += (expected - mean) * swept
            old = s.pressure[i]
            opened = s.command[i] == F(0.0)
            drain = old if opened else F(0.0)
            free = swept if opened else F(0.0)
            s.loss += (
                mean * (s.return_flow[i] - (s.flow[i] - bypass))
                + (F(0.5) * c * drain * drain + LIMIT[j] * relief) / dt
            )
            s.bypass[i] = bypass
            s.return_flow[i] += (wp.max(-free, F(0.0)) + c * drain) / dt
            s.makeup[i] = (makeup + wp.max(free, F(0.0))) / dt
            s.relief[i] = relief / dt
            net = s.flow[i] - bypass + s.makeup[i] - s.return_flow[i] - s.relief[i]
            s.volume_error += wp.abs(net * dt - swept - c * (end - old))
            s.pressure[i] = end
            s.stored += F(0.5) * c * end * end
    for j in range(14):
        s.work += F(ctrl[w, j]) * (F(q[w, j + 7]) - F(before[w, j + 7]))
    s.residual = (s.shaft - s.loss) * dt - s.work - (s.stored - previous)
    lag[w] = gap
    oil[w] = s
    valid = wp.isfinite(s.residual) and wp.isfinite(s.volume_error)
    for j in range(21):
        valid = valid and wp.isfinite(q[w, j])
    for j in range(20):
        valid = valid and wp.isfinite(v[w, j])
    if not valid:
        overflow[w] = overflow[w] | (1 << 30)
