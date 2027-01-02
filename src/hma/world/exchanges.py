"""Isolated CPU wrist and packet balances on flat uncompacted sand, in SI units.
The bed absorbs contact and impact impulse without a solved velocity. Each transfer
may dissipate energy. Flight must conserve it at every sample, including first contact.
"""

import numpy as np
import warp as wp

from hma.machine.kinematics import BUCKET_LENGTH
from hma.world import column, flight, payload
from hma.world.balance import PAYLOAD_CENTRE
from hma.world.cutting import Cutting
from hma.world.material import SAND

_G = 9.81
_GRAVITY = np.array([0, 0, -_G])
_LIMITS = dict(
    excess_J=1e-4, load_error_J=1e-4, error_Ns=1e-4, error_Nms=1e-4, error_kg=1e-5, error_m=1e-8
)


def _impulse(arm, momentum):
    return np.r_[np.cross(arm, momentum), momentum]


def _wrist(event, dx, dt, recoil=True):
    """A level cut removes a layer centred halfway down to the lip.

    Compare pickup and release at the current pose, carry through one translation.
    Reverse one free-flight step to recover launch independently of the recoil record.
    For a load starting at rest with no spring stretch, the backward Euler loss in
    the first step equals its new kinetic plus spring energy.
    """
    sweep = event in ("pickup", "spill")
    tool = Cutting(1, dx, dt, "cpu")
    load = payload.Payload(1, dt, "cpu")
    n = round(4 / dx)
    height = wp.zeros((1, n, n), dtype=float)
    compaction = wp.zeros_like(height)
    pose = wp.zeros((1, 2), dtype=wp.transform)
    velocity = wp.zeros((1, 2), dtype=wp.spatial_vector)
    wrench = wp.zeros_like(velocity)
    a = np.radians(180 if event == "release" else 225)
    c, s = np.cos(a), np.sin(a)
    arm = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ PAYLOAD_CENTRE
    tip_z = -0.05 if sweep else 1.5
    origin = np.array([-s * BUCKET_LENGTH, 0, tip_z - c * BUCKET_LENGTH])
    pose.numpy()[0, 1] = [*origin, 0, np.sin(a / 2), 0, np.cos(a / 2)]
    twist = velocity.numpy()[0, 1]
    initial = 0.0
    prior = np.zeros(3)
    if sweep:
        tool.apply(height, compaction, pose, velocity, wrench)
        distance = (1 if event == "spill" else -1) * 1.2 * dx / 16
        pose.numpy()[0, 1, 0] += distance
        twist[3] = distance / dt
    else:
        if event == "carry":
            initial = 250.0
            twist[3:] = [0.5, -0.25, 0.75]
        else:
            initial = 1.0
            twist[:] = [0, 0.5, 0, -1, 0.25, -1]
            prior = twist[3:] + np.cross(twist[:3], arm)
        tool.inventory.numpy()[0, :2] = initial
        state = load._loads.numpy()[0]
        state["mass"], state["velocity"] = initial, prior

    tool.apply(height, compaction, pose, velocity, wrench)
    cut, held, spilled, dumped = tool.inventory.numpy()[0]
    gravity = _impulse(arm, held * dt * _GRAVITY)
    contact = gravity - dt * wrench.numpy()[0, 1].astype(float) if sweep else np.zeros(6)
    air = tool._flight
    load.apply(pose, velocity, tool.inventory, wrench, flight=air if recoil else None)
    wrist = -dt * wrench.numpy()[0, 1].astype(float)
    state = load._loads.numpy()[0]
    u = state["velocity"].astype(float)
    offset = state["offset"].astype(float)
    spring = payload._OMEGA * offset
    change = _impulse(arm, held * u - initial * prior)
    internal = 0.5 * (held * (u @ u + spring @ spring) - initial * (prior @ prior))
    lifted = (held - initial) * (origin[2] + arm[2])
    if event == "carry":
        lifted += held * twist[5] * dt
    removed = -SAND.density * dx**2 * height.numpy().sum(dtype=float)
    bed = -0.5 * tip_z * removed * _G

    packets = air.particles.numpy()[0, : flight.STREAMS]
    m = packets[:, 3]
    v = air.velocity.numpy()[0, : flight.STREAMS] - dt * _GRAVITY
    p = packets[:, :3] - dt * (v + 0.5 * dt * _GRAVITY)
    launch = m @ (0.5 * (v * v).sum(axis=1) + _G * p[:, 2])
    change += np.r_[m @ np.cross(p - pose.numpy()[0, 1, :3], v), m @ v]
    residual = change - (wrist + gravity - contact)
    work = wrist @ twist
    delta = internal + lifted * _G + bed + launch
    result = dict(
        kg={"pickup": held, "carry": held, "spill": spilled, "release": dumped}[event],
        packets=int(np.count_nonzero(m)),
        work_J=work,
        bed_J=bed,
        load_J=internal + lifted * _G,
        launch_J=launch,
        delta_J=delta,
        excess_J=delta - work,
        moving_Ns=change[3:].tolist(),
        bed_Ns=contact[3:].tolist(),
        error_Ns=np.linalg.norm(residual[3:]),
        error_Nms=np.linalg.norm(residual[:3]),
        error_kg=max(
            abs(cut - initial - removed),
            abs(cut - held - spilled - dumped),
            abs(m.sum() - spilled - dumped),
            abs(m.sum() - tool.airborne.numpy()[0]),
            abs(held - state["mass"]),
        ),
    )
    if event in ("pickup", "carry"):
        damping = 2 * payload._OMEGA * held * (offset @ offset) / dt
        inertia_work = (wrist + gravity - contact) @ twist
        result.update(
            damping_J=damping,
            backward_euler_loss_J=internal,
            load_error_J=abs(inertia_work - 2 * internal - damping),
        )
    return result


def _flight(trace, duration, dt):
    t = np.minimum(np.arange(len(trace)) * dt, duration)[:, None]
    p, v, m = trace[:, :3], trace[:, 3:6], trace[:, 6]
    energy = m * (0.5 * (v * v).sum(axis=1) + _G * p[:, 2])
    momentum = m[:, None] * v
    angular = np.cross(p, momentum)
    torque_integral = m[0] * np.cross(t * p[0] + 0.5 * t**2 * v[0], _GRAVITY)
    return dict(
        kg=m[0],
        steps=len(trace) - 1,
        delta_J=energy[-1] - energy[0],
        excess_J=max(np.abs(energy - energy[0]).max(), np.abs(np.diff(energy)).max()),
        error_Ns=np.linalg.norm(momentum - momentum[0] - m[0] * t * _GRAVITY, axis=1).max(),
        error_Nms=np.linalg.norm(angular - angular[0] - torque_integral, axis=1).max(),
        error_m=np.linalg.norm(p - p[0] - t * v[0] - 0.5 * t**2 * _GRAVITY, axis=1).max(),
        error_kg=np.abs(m - m[0]).max(),
    )


def _cone(x, y, n, dx):
    """Shares of a clump on flat soil, falling off linearly to 300 mm from where it lands.

    They add up over the contact cells of each column.
    """
    side = column.parts(dx)
    axis = (np.arange(n * side) - (n * side - 1) / 2) * dx / side
    share = np.maximum(0, 0.3 - np.hypot(axis[:, None] - x, axis - y))
    return share.reshape(n, side, n, side).sum(axis=(1, 3)) / share.sum()


def _drop(dx, dt):
    """Drop a packet past a resting bucket in the solver that digs.

    The soil takes the packet in the step it lands. Its last velocity gives the time it fell in
    that step, and so where it was. The shape of the deposit tells independently where it landed.
    """
    tool = Cutting(1, dx, dt, "cpu")
    air = tool._flight
    n = round(4 / dx)
    height = wp.zeros((1, n, n), dtype=float)
    compaction = wp.zeros_like(height)
    pose = wp.zeros((1, 2), dtype=wp.transform)
    pose.numpy()[0, 1] = [0, 0, 3 + BUCKET_LENGTH, 0, 1, 0, 0]
    twist = wp.zeros((1, 2), dtype=wp.spatial_vector)
    wrench = wp.zeros_like(twist)
    scale = SAND.density * dx**2
    packet = air.particles.numpy()[0, 0]
    velocity = air.velocity.numpy()[0, 0]
    packet[:] = [0.03, -0.1, 1, 2]
    velocity[:] = [1, -0.25, 0.5]
    air.live.fill_(1)
    air.airborne.fill_(packet[3])
    duration = (velocity[2] + np.sqrt(velocity[2] ** 2 + 2 * _G * packet[2])) / _G
    trace = np.empty((int(np.ceil(duration / dt)) + 1, 7))
    for i, row in enumerate(trace):
        if i:
            tool.apply(height, compaction, pose, twist, wrench)
        row[:3], row[3:6], row[6] = packet[:3], velocity, packet[3]
        if air.live.numpy()[0] != int(i < len(trace) - 1):
            raise RuntimeError(f"Unexpected flight termination at step {i}")
    if air.airborne.numpy()[0] or packet.any() or wrench.numpy().any():
        raise RuntimeError("Incomplete impact")
    before, last = trace[-2:]
    fallen = (before[5] - last[5]) / _G
    last[:3] = before[:3] + fallen * before[3:6] + 0.5 * fallen**2 * _GRAVITY
    last[6] = before[6]
    incoming = last[6] * (0.5 * (velocity @ velocity) + _G * last[2])
    h = height.numpy()[0].astype(float)
    gain = 0.5 * _G * scale * (h * h).sum()
    impact = dict(
        kg=scale * h.sum(),
        incoming_J=incoming,
        bed_J=gain,
        excess_J=gain - incoming,
        bed_Ns=(last[6] * velocity).tolist(),
        error_kg=abs(scale * h.sum() - last[6]),
        error_m=abs(h - last[6] / scale * _cone(*last[:2], n, dx)).max(),
    )
    healthy = _flight(trace, duration, dt)
    trace[len(trace) // 2, 3] += 0.5
    return healthy, impact, _flight(trace, duration, dt)


def _catch(y, mass):
    centres = np.linspace(-0.475, 0.475, 9501)
    left, right = centres - 0.05, centres + 0.05
    expected = 120 * (np.minimum(right, 0.425) - np.maximum(left, -0.425)) / 0.85
    order = np.argsort(y)
    cumulative = np.r_[0, mass[order].cumsum()]
    lo, hi = np.searchsorted(y[order], [left, right])
    caught = cumulative[hi] - cumulative[lo]
    return dict(
        centre_kg=caught[4750],
        shifted_kg=caught[6150],
        edge_kg=caught[9000],
        worst_kg=np.max(abs(caught - expected)),
    )


def _pour(dx, hz):
    """Measure a 120 kg sheet crossing a horizontal catch plane before bed spreading."""
    tool = Cutting(1, dx, 1 / hz, "cpu")
    tool.inventory.numpy()[0, :2] = 120
    height = wp.zeros((1, round(4 / dx), round(4 / dx)), dtype=float)
    compaction = wp.zeros_like(height)
    pose = wp.zeros((1, 2), dtype=wp.transform)
    pose.numpy()[0, 1] = [0, 0, 2 + BUCKET_LENGTH, 0, 1, 0, 0]
    velocity = wp.zeros((1, 2), dtype=wp.spatial_vector)
    wrench = wp.zeros_like(velocity)
    for _ in range(hz // 8):
        tool.apply(height, compaction, pose, velocity, wrench)
    tool.check()
    packets = tool.particles.numpy()[0]
    live = packets[:, 3] > 0
    x, y, z, mass = packets[live].T
    vx, vy, vz = tool._flight.velocity.numpy()[0, live].T
    t = (vz + np.sqrt(vz**2 + 2 * _G * z)) / _G
    x, y = x + vx * t, y + vy * t
    result = _catch(y, mass)
    result.update(
        kg=mass.sum(),
        longitudinal_m=np.average(x, weights=mass),
        variance_m2=np.average(y * y, weights=mass),
        error_kg=abs(mass.sum() - 120),
    )
    return result, _catch(np.zeros_like(y), mass)


def _violations(result):
    errors = [] if result["kg"] > 0 else ["missing"]
    return errors + [k for k, limit in _LIMITS.items() if k in result and not result[k] <= limit]


def exchanges(dx=0.05, hz=256):
    """Absolute per-event limits allow float32 wrist/column rounding and float64 flight."""
    dt = 1 / hz
    events, controls, failures = {}, {}, []
    try:
        with wp.ScopedDevice("cpu"):
            for name in ("pickup", "carry", "spill", "release"):
                events[name] = _wrist(name, dx, dt)
            events["pour"], controls["concentrated"] = _pour(dx, hz)
            events["flight"], events["impact"], controls["one_step_kick"] = _drop(dx, dt)
            controls["no_recoil"] = _wrist("release", dx, dt, recoil=False)
    except RuntimeError as error:
        failures.append(str(error))
    for name, result in events.items():
        failures.extend(f"{name} {k}" for k in _violations(result))
    for name, result in controls.items():
        if name == "concentrated":
            limit = 0.5 if hz == 1024 else 1.5
            if events["pour"]["worst_kg"] > limit:
                failures.append("Offset catch outside sampling tolerance")
            if result["worst_kg"] <= limit:
                failures.append("Missed concentrated stream")
            result["detected"] = bool(result["worst_kg"] > limit)
            result["limit_kg"] = limit
            continue
        result["detected"] = _violations(result)
        if not {"excess_J", "error_Ns", "error_Nms"}.issubset(result["detected"]):
            failures.append(f"Missed control {name}")
    return dict(events=events, controls=controls, limits=_LIMITS.copy(), failures=failures)
