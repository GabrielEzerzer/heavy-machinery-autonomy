"""Pressure-controlled ports on a shared rail. Meter oil, predict stroke, then settle the
chamber inventory against the actual motion. All pressures are relative to the tank.
"""

import mujoco as mj
import numpy as np

from hma.world import chambers, pumps, transmission
from hma.world.articulation import joint_torques
from hma.world.drive import RADIUS, ROLLERS, SPEED

COMPLIANCE = np.array([4, 10, 7, 4, 2, 2], dtype=float)[:, None] * 1e-12
RATED = 65_000.0
RESPONSE = 0.012
INLET = np.array([105, 210, 210, 105, 105, 105])[:, None] / 60_000
PORTS = ("pressure", "command", "request", "flow", "return_flow", "relief", "makeup")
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


def demands(model, data, target, left, right):
    speed = transmission.rates(data.qvel)[4:]
    belt = [
        0.0 if request is None else 12000 * (np.clip(request, -SPEED, SPEED) / RADIUS - rate)
        for request, rate in zip((left, right), speed, strict=True)
    ]
    return np.r_[joint_torques(model, data, target), belt]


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

    def apply(self, data, effort=None, *, command=None):
        jac = transmission.lever(data.qpos)
        if command is None:
            command = transmission.targets(jac, effort)
        else:
            command = np.asarray(command, dtype=float)
        if command.shape != (6, 2) or not ((command >= 0) & (command <= transmission.LIMIT)).all():
            raise ValueError("Expected twelve valve pressure requests within port limits")
        self.velocity = data.qvel[6:].copy()
        predicted = self.dt * jac * transmission.rates(data.qvel)[:, None]
        self.open_return = command == 0
        s = self.sample
        old = s["pressure"]
        swept_rate = predicted / self.dt
        meter = swept_rate + ((command - old) * COMPLIANCE - 0.5 * predicted) / RESPONSE
        setting = np.clip(
            old + self.dt * np.minimum(meter, INLET) / COMPLIANCE, 0, transmission.LIMIT
        )
        setting[self.open_return] = 0
        correction = (setting - old) * COMPLIANCE / self.dt
        request = np.maximum(0, correction)
        supply = pumps.allocate(setting, request, power=self.power, priority=self.priority)
        self.charged = np.minimum(setting, old + supply.flow * self.dt / COMPLIANCE)
        s["command"] = command
        s["request"] = request
        s["flow"] = supply.flow
        s["return_flow"] = np.maximum(-correction, 0)
        s["rail"], s["shaft"], s["limited"] = supply.pressure, supply.shaft, supply.limited
        s["loss"] = supply.loss + np.sum(
            (setting - 0.5 * (old + self.charged)) * supply.flow
            + 0.5 * (old + self.charged) * s["return_flow"]
        )
        pressure = chambers.sweep(self.charged, predicted, COMPLIANCE, transmission.LIMIT).mean
        data.ctrl[:] = transmission.torques(jac, np.where(self.open_return, 0, pressure))

    def settle(self, data):
        s = self.sample
        position = transmission.volume(data.qpos)
        swept = position - self.position
        self.position = position
        result = chambers.sweep(
            self.charged, np.where(self.open_return, 0, swept), COMPLIANCE, transmission.LIMIT
        )
        free = np.where(self.open_return, swept, 0)
        s["return_flow"] += np.maximum(-free, 0) / self.dt
        s["makeup"] = (result.makeup + np.maximum(free, 0)) / self.dt
        s["relief"] = result.relief / self.dt
        s["loss"] += np.sum(transmission.LIMIT * s["relief"])
        net = (s["flow"] + s["makeup"] - s["return_flow"] - s["relief"]) * self.dt
        s["volume_error"] = np.abs(
            net - swept - COMPLIANCE * (result.pressure - s["pressure"])
        ).sum()
        s["pressure"] = result.pressure
        previous = float(s["stored"])
        s["stored"] = chambers.energy(result.pressure, COMPLIANCE)
        s["work"] = 0.5 * self.dt * (data.ctrl @ (self.velocity + data.qvel[6:]))
        s["residual"] = (s["shaft"] - s["loss"]) * self.dt - s["work"] - (s["stored"] - previous)
