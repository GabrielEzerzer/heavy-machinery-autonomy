"""Pressure-controlled ports on a shared rail. Meter oil, predict stroke, then settle the
chamber inventory against the actual motion. All pressures are relative to the tank.
"""

import mujoco as mj
import numpy as np

from hma.world import chambers, pumps, transmission
from hma.world.articulation import _VISCOUS_DAMPING, joint_torques
from hma.world.drive import RADIUS, ROLLERS, SPEED, TRACTION

COMPLIANCE = np.array([4, 10, 7, 4, 2, 2], dtype=float)[:, None] * 1e-12
RATED = 65_000.0
RESPONSE = 0.012
LOAD_FILTER = 0.025
TRAVEL_GAIN = 12_000.0
BRAKE_GAIN = 24_000.0
BRAKE_TIME = 0.07
BRAKE_LIMIT = TRACTION * RADIUS
BRAKE_REVERSE = BRAKE_GAIN * 0.03 / RADIUS
LOAD_LIMIT = np.array([20_000, 80_000, 40_000, 12_000], dtype=float)
INLET = np.array([105, 210, 210, 105, 105, 105])[:, None] / 60_000
PORTS = ("pressure", "command", "request", "flow", "bypass", "return_flow", "relief", "makeup")
SCALARS = ("rail", "shaft", "limited", "stored", "loss", "work", "residual", "volume_error")
SAMPLE = np.dtype([(name, "f8", (6, 2)) for name in PORTS] + [(name, "f8") for name in SCALARS])


def validate(oil, priority, power, count):
    if (
        not isinstance(oil, np.ndarray)
        or oil.dtype != SAMPLE
        or oil.shape != (count,)
        or not np.isfinite(oil.view(np.float64)).all()
        or not isinstance(priority, np.ndarray)
        or priority.shape != (6, 2)
        or priority.dtype != bool
        or not isinstance(power, (int, float))
        or not pumps.AUXILIARY < power <= RATED
        or np.any(oil["shaft"] > power + 1e-6)
        or np.any(oil["rail"] > pumps.RELIEF)
        or np.any(oil["flow"].sum(axis=(1, 2)) > pumps.MAX_FLOW + 1e-12)
        or np.any(oil["flow"] > oil["request"] + 1e-12)
        or np.any(oil["bypass"] > oil["flow"])
        or np.any(oil["request"] > INLET + 1e-12)
        or not np.allclose(
            oil["shaft"][1:],
            pumps.AUXILIARY + oil["rail"][1:] * oil["flow"][1:].sum((1, 2)) / pumps.EFFICIENCY,
            rtol=1e-10,
        )
        or np.any(oil["pressure"] > transmission.LIMIT)
        or np.any(oil["command"] > transmission.LIMIT)
        or np.any(oil["limited"] != (oil["limited"] == 1))
        or any(np.any(oil[k] < 0) for k in (*PORTS, "rail", "shaft", "stored", "loss"))
    ):
        raise ValueError("Invalid hydraulic recording")


def track_loads(model, data):
    rollers = {
        model.geom(f"{name}_{i}").id: side
        for side, name in enumerate(("left", "right"))
        for i in range(ROLLERS)
    }
    loads = np.zeros(2)
    force = np.empty(6)
    for i, contact in enumerate(data.contact):
        side = rollers.get(contact.geom[1])
        if side is not None:
            mj.mj_contactForce(model, data, i, force)
            loads[side] += force[:3] @ contact.frame.reshape(3, 3)[:, 2]
    return loads


def demands(model, data, target, left, right, *, compensation=0.0):
    if any(v is not None and not np.isfinite(v) for v in (left, right)):
        raise ValueError("Expected finite track speeds")
    speed = transmission.rates(data.qvel)[4:]
    belt = np.zeros(2)
    for i, request in enumerate((left, right)):
        if request == 0:
            belt[i] = -BRAKE_GAIN * speed[i]
        elif request is not None:
            belt[i] = TRAVEL_GAIN * (np.clip(request, -SPEED, SPEED) / RADIUS - speed[i])
    return np.r_[joint_torques(model, data, target, compensation=compensation), belt]


class Circuit:
    def __init__(self, model, data, *, power=RATED, priority=None):
        if not pumps.AUXILIARY < power <= RATED:
            raise ValueError("Expected shaft power above auxiliaries and within the engine rating")
        self.power = power
        self.priority = priority
        self.dt = model.opt.timestep
        self.sample = np.zeros((), dtype=SAMPLE)
        self.sample["pressure"] = transmission.targets(
            transmission.lever(data.qpos), np.r_[data.qfrc_bias[6:10], 0, 0]
        )
        self.sample["stored"] = chambers.energy(self.sample["pressure"], COMPLIANCE)
        self.position = transmission.volume(data.qpos)
        self.lag = np.zeros(1)
        self._previous = None
        self._speed = None
        self.compensation = np.zeros(4)
        self.brake = np.zeros(2)

    def _observe(self, model, data):
        """Track through soil using a filtered torque residual from consecutive measurements."""
        speed = data.qvel[6:10]
        torque = (transmission.lever(data.qpos)[:4] * self.sample["pressure"][:4]).sum(axis=1)
        if self._previous is not None:
            old_speed, old_torque = self._previous
            acceleration = np.zeros(model.nv)
            acceleration[6:10] = (speed - old_speed) / self.dt
            inertia = np.empty(model.nv)
            mj.mj_mulM(model, data, inertia, acceleration)
            nominal = inertia[6:10] + data.qfrc_bias[6:10] + speed * _VISCOUS_DAMPING
            residual = np.clip(0.5 * (old_torque + torque) - nominal, -LOAD_LIMIT, LOAD_LIMIT)
            self.compensation -= np.expm1(-self.dt / LOAD_FILTER) * (residual - self.compensation)
        self._previous = speed.copy(), torque

    def request(self, model, data, target, left, right, *, observe=True):
        """Integrate belt speed within the remaining torque capacity. Allow small spring recoil."""
        if observe:
            self._observe(model, data)
        effort = demands(
            model, data, target, left, right, compensation=self.compensation if observe else 0.0
        )
        for i, request in enumerate((left, right)):
            if request != 0:
                self.brake[i] = 0
                continue
            j = i + 4
            damping = effort[j]
            limit = max(0, BRAKE_LIMIT - abs(damping))
            if self.brake[i] * damping < 0 and abs(damping) > BRAKE_REVERSE:
                self.brake[i] = 0
            effort[j] += self.brake[i]
            self.brake[i] = np.clip(self.brake[i] + self.dt / BRAKE_TIME * damping, -limit, limit)
        return effort

    def apply(self, data, effort=None, *, command=None):
        """Meter oil for the speed expected once the step ends, so a moving cylinder stays full."""
        jac = transmission.lever(data.qpos)
        if command is None:
            command = transmission.targets(jac, effort)
        else:
            command = np.asarray(command, dtype=float)
            self._previous = None
            self.compensation.fill(0)
            self.brake.fill(0)
        if command.shape != (6, 2) or not ((command >= 0) & (command <= transmission.LIMIT)).all():
            raise ValueError("Expected twelve valve pressure requests within port limits")
        self.before = data.qpos.copy()
        speed = transmission.rates(data.qvel)
        last = speed if self._speed is None else self._speed
        self._speed = speed
        self.rate = rate = jac * (2 * speed - last)[:, None]
        self.open_return = command == 0
        s = self.sample
        old = s["pressure"]
        meter = rate + (command - old) * COMPLIANCE / RESPONSE
        request = np.where(self.open_return, 0, np.clip(meter, 0, INLET))

        def pressure_at_flow(flow):
            return np.minimum(
                transmission.LIMIT, old + self.dt * np.maximum(flow - rate, 0) / COMPLIANCE
            )

        supply = pumps.allocate(
            pressure_at_flow(request),
            request,
            power=self.power,
            priority=self.priority,
            pressure_at_flow=pressure_at_flow,
        )
        s["command"] = command
        s["request"] = request
        s["flow"] = supply.flow
        s["return_flow"] = np.where(self.open_return, 0, np.maximum(-meter, 0))
        s["rail"], s["shaft"], s["limited"] = supply.pressure, supply.shaft, supply.limited
        s["loss"] = supply.shaft - supply.pressure * supply.flow.sum()
        self.start = np.where(self.open_return, 0, old)
        self.net = (supply.flow - s["return_flow"]) * self.dt
        predicted, _ = self._sweep(rate * self.dt)
        data.ctrl[:] = transmission.torques(jac, predicted.mean)

    def _sweep(self, swept):
        s = self.sample
        capacity = np.maximum(0, swept + COMPLIANCE * (s["rail"] - self.start))
        bypass = np.maximum(0, s["flow"] - capacity / self.dt)
        change = np.where(self.open_return, 0, swept) - self.net + bypass * self.dt
        return chambers.sweep(self.start, change, COMPLIANCE, transmission.LIMIT), bypass

    def settle(self, data):
        """Settle the oil from the strokes that really happened.

        The machine was pushed at the pressure expected from its predicted speed. lag is the energy
        in J by which that push exceeds the work of the settled oil over the same swept volume. It
        is worked out afresh, so a push at a wrong pressure shows.
        """
        s = self.sample
        expected = self._sweep(self.rate * self.dt)[0].mean
        position = transmission.volume(data.qpos)
        swept = position - self.position
        self.position = position
        result, s["bypass"] = self._sweep(swept)
        self.lag[0] = np.sum((expected - result.mean) * swept)
        drain = s["pressure"] - self.start
        s["loss"] += np.sum(
            (s["rail"] - result.mean) * (s["flow"] - s["bypass"])
            + s["rail"] * s["bypass"]
            + result.mean * s["return_flow"]
            + 0.5 * COMPLIANCE * drain**2 / self.dt
        )
        free = np.where(self.open_return, swept, 0)
        s["return_flow"] += (np.maximum(-free, 0) + COMPLIANCE * drain) / self.dt
        s["makeup"] = (result.makeup + np.maximum(free, 0)) / self.dt
        s["relief"] = result.relief / self.dt
        s["loss"] += np.sum(transmission.LIMIT * s["relief"])
        net = (s["flow"] - s["bypass"] + s["makeup"] - s["return_flow"] - s["relief"]) * self.dt
        s["volume_error"] = np.abs(
            net - swept - COMPLIANCE * (result.pressure - s["pressure"])
        ).sum()
        s["pressure"] = result.pressure
        previous = float(s["stored"])
        s["stored"] = chambers.energy(result.pressure, COMPLIANCE)
        s["work"] = data.ctrl @ (data.qpos[7:] - self.before[7:])
        s["residual"] = (s["shaft"] - s["loss"]) * self.dt - s["work"] - (s["stored"] - previous)
