"""A loaded drive, stop, raise, swing and lower on a rigid pad."""

import hashlib
import warnings
from importlib.metadata import version
from pathlib import Path
from zipfile import BadZipFile

import mujoco as mj
import numpy as np

from hma.world.articulation import articulated_model, joint_torques, sync
from hma.world.clearance import Clearance
from hma.world.drive import drive_torques
from hma.world.excavator import POSES
from hma.world.hydraulic import COMPLIANCE, RATED, Circuit, validate
from hma.world.physics import _STATE, _Cuda
from hma.world.transmission import volume

PAYLOAD_KG = 250
NEAR_LIFT_KG = 2600
DURATION = 15
_READY = np.radians(POSES["Ready"])
_RAISED = np.radians([0, -45, 95, 60])
_SIDE = np.radians([90, 0, 0, 0])


def command(t, combined=False):
    if t < 0.25:
        return "Settle", _READY, 0
    if combined and t < 12:
        speed = min(1.25, 2 * (t - 0.25), max(0, 2 * (2.5 - t)))
        return "Combined" if speed else "Hold", _RAISED + _SIDE, speed
    if t < 2.5:
        return "Travel", _READY, min(0.8, 1.6 * (t - 0.25))
    if t < 4:
        return "Brake", _READY, max(0, 0.8 - 1.6 * (t - 2.5))
    if t < 6.5:
        return "Raise", _RAISED, 0
    if t < 12:
        return "Swing", _RAISED + _SIDE, 0
    return "Lower" if t < DURATION else "Finished", _READY + _SIDE, 0


def _signature(model):
    buffer = np.empty(mj.mj_sizeModel(model), dtype=np.uint8)
    mj.mj_saveModel(model, buffer=buffer)
    return hashlib.sha256(buffer).hexdigest()


def _validate_balance(model, frames, oil):
    if any(np.any(oil[k][0]) for k in oil.dtype.names if k not in ("pressure", "stored")):
        raise ValueError("Invalid hydraulic recording at reset")
    if np.any(oil["volume_error"] < 0) or oil["volume_error"].sum() > 1e-6:
        raise ValueError("Invalid hydraulic recording volume error")

    dt = model.opt.timestep
    displacement = np.diff(frames[:, 7 : model.nq], axis=0)
    work = (frames[1:, -model.nu :] * displacement).sum(axis=1)
    stored = (0.5 * COMPLIANCE * oil["pressure"] ** 2).sum(axis=(1, 2))
    net = (oil["shaft"][1:] - oil["loss"][1:]) * dt
    residual = net - work - np.diff(stored)
    for name, start, expected in (
        ("stored", 0, stored),
        ("work", 1, work),
        ("residual", 1, residual),
    ):
        matches = np.isclose(oil[name][start:], expected, rtol=0, atol=1e-10)
        if not matches.all():
            tick = start + np.argmin(matches)
            raise ValueError(f"Invalid hydraulic recording {name} at tick {tick}")

    s = oil[1:]
    flow = s["flow"] - s["bypass"] + s["makeup"] - s["return_flow"] - s["relief"]
    swept = np.diff([volume(q) for q in frames[:, : model.nq]], axis=0)
    compression = COMPLIANCE * np.diff(oil["pressure"], axis=0)
    if np.abs(flow * dt - swept - compression).sum() > 1e-6:
        raise ValueError("Invalid hydraulic recording chamber volume balance")

    shaft = s["shaft"].sum() * dt
    if abs(residual.sum()) > 0.02 * shaft:
        worst = np.argmax(abs(residual))
        warnings.warn(
            f"Hydraulic energy discrepancy exceeds 2% of shaft input "
            f"({residual.sum():.3f} J over {shaft:.3f} J). "
            f"Largest interval error {residual[worst]:.3f} J at tick {worst + 1}",
            RuntimeWarning,
            stacklevel=3,
        )


class Cycle:
    scene = "cycle"

    def __init__(
        self,
        *,
        device="cuda:0",
        hz=256,
        replay=None,
        near_lift=False,
        hydraulic=False,
        combined=False,
        power=RATED,
        priority=None,
    ):
        self.hydraulic = hydraulic
        self.combined = combined
        self.power = power
        self.priority = np.zeros((6, 2), dtype=bool) if priority is None else np.array(priority)
        if self.priority.shape != (6, 2) or self.priority.dtype != bool:
            raise ValueError("Expected a priority mask for twelve ports")
        if combined and near_lift:
            raise ValueError("Select the overload or simultaneous motion")
        self.oil_trace = None
        if not hydraulic and (combined or power != RATED or priority is not None):
            raise ValueError("Shared demands require hydraulics")
        self.payload = NEAR_LIFT_KG if near_lift else PAYLOAD_KG
        self.device = device
        self.trace = None
        if replay is not None:
            if near_lift or combined or priority is not None or power != RATED:
                raise ValueError("Replay sets the load and controls. Omit near_lift and settings.")
            try:
                archive = np.load(replay, allow_pickle=False)
                if not isinstance(archive, np.lib.npyio.NpzFile):
                    raise ValueError("Expected an NPZ cycle recording")
                with archive:
                    hz = archive["hz"].item()
                    self.trace = archive["frames"]
                    self.payload = archive["payload_kg"].item()
                    if self.payload not in (PAYLOAD_KG, NEAR_LIFT_KG):
                        raise ValueError("Unexpected bucket mass")
                    signature = archive["model_sha256"].item()
                    if hydraulic != ("oil" in archive):
                        raise ValueError("Select the scene that made the recording")
                    if hydraulic:
                        self.oil_trace = archive["oil"]
                        self.combined = archive["combined"].item()
                        self.power = archive["power"].item()
                        self.priority = archive["priority"]
            except (AttributeError, BadZipFile, EOFError, KeyError) as error:
                raise ValueError("Incomplete cycle recording") from error
        if type(hz) is not int or hz not in (256, 512):
            raise ValueError("Expected 256 or 512 Hz")
        self.model = articulated_model(self.payload, tracks=True)
        self._clearance = Clearance(self.model)
        self.model.opt.timestep = 1 / hz
        self.data = mj.MjData(self.model)
        if self.trace is not None:
            size = self.model.nq + self.model.nv + self.model.nu
            if (
                not isinstance(self.trace, np.ndarray)
                or self.trace.shape != (DURATION * hz + 1, size)
                or self.trace.dtype != np.float64
                or not np.isfinite(self.trace).all()
                or not np.allclose(np.linalg.norm(self.trace[:, 3:7], axis=1), 1, atol=1e-5)
            ):
                raise ValueError("Invalid cycle recording")
            if _signature(self.model) != signature:
                raise ValueError("Recording uses a different compiled model")
            if hydraulic:
                validate(self.oil_trace, self.priority, self.power, len(self.trace))
                _validate_balance(self.model, self.trace, self.oil_trace)
                if type(self.combined) is not bool or (
                    self.combined and self.payload != PAYLOAD_KG
                ):
                    raise ValueError("Invalid hydraulic scenario")
        self.hz = hz
        self._cuda = None if device == "cpu" or replay is not None else _Cuda(self.model, device)
        self.reset()

    def reset(self):
        if self._cuda is not None:
            self._cuda.reset()
        mj.mj_resetDataKeyframe(self.model, self.data, 0)
        self.index = 0
        if self.trace is not None:
            self._restore()
        sync(self.model, self.data)
        if self.hydraulic:
            self.oil = Circuit(
                self.model,
                self.data,
                power=self.power,
                priority=self.priority if self.priority.any() else None,
            )

    @property
    def reading(self):
        return self.oil.sample if self.oil_trace is None else self.oil_trace[self.index]

    @property
    def finished(self):
        return self.index == DURATION * self.hz

    def _restore(self):
        m, d = self.model, self.data
        frame = self.trace[self.index]
        d.time = self.index / self.hz
        d.qpos[:] = frame[: m.nq]
        d.qvel[:] = frame[m.nq : m.nq + m.nv]
        d.ctrl[:] = frame[-m.nu :]

    def step(self, count=1):
        if type(count) is not int or count < 1:
            raise ValueError("Step count must be a positive integer")
        count = min(count, DURATION * self.hz - self.index)
        if self.trace is not None:
            self.index += count
            self._restore()
            sync(self.model, self.data)
            return
        for _ in range(count):
            _, target, speed = command(self.index / self.hz, self.combined)
            self.drive(target, speed, speed)

    def drive(self, target, left, right, *, valves=None):
        if self.trace is not None or self.finished:
            raise ValueError("Expected a live, unfinished cycle")
        m, d = self.model, self.data
        if self.hydraulic:
            effort = (
                None
                if valves is not None
                else self.oil.request(m, d, target, left, right, observe=False)
            )
            self.oil.apply(d, effort, command=valves)
        else:
            if valves is not None:
                raise ValueError("Valve commands require hydraulics")
            d.ctrl[:4] = joint_torques(m, d, target)
            d.ctrl[4:] = drive_torques(m, d, left, right)
        if self._cuda is None:
            mj.mj_step(m, d)
        else:
            mj.mj_setState(m, d, self._cuda.step(1, d.ctrl), _STATE)
        self.index += 1
        if not np.isfinite(d.qpos).all() or d.time != self.index / self.hz:
            raise RuntimeError(f"Invalid dynamics at step {self.index}")
        sync(m, d)
        self._clearance.check(d)
        if self.hydraulic:
            self.oil.settle(d)

    def record(self, path):
        if self.trace is not None:
            raise ValueError("Cannot record a replay")
        if Path(path).exists():
            raise FileExistsError(f"Recording already exists: {path}")
        self.reset()
        d = self.data
        frames = [np.concatenate((d.qpos, d.qvel, d.ctrl))]
        oil = [self.reading.copy()] if self.hydraulic else []
        while not self.finished:
            self.step()
            frames.append(np.concatenate((d.qpos, d.qvel, d.ctrl)))
            if self.hydraulic:
                oil.append(self.reading.copy())
        packages = ["mujoco", "numpy"]
        if self._cuda is not None:
            packages.extend(["mujoco-warp", "warp-lang"])
        with open(path, "xb") as file:
            np.savez(
                file,
                frames=frames,
                hz=self.hz,
                payload_kg=self.payload,
                model_sha256=_signature(self.model),
                device=self.device,
                versions=[f"{p}=={version(p)}" for p in packages],
                **(
                    dict(oil=oil, combined=self.combined, power=self.power, priority=self.priority)
                    if self.hydraulic
                    else {}
                ),
            )
