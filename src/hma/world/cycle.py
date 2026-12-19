"""A loaded drive, stop, raise, swing and lower on a rigid pad."""

from importlib.metadata import version

import mujoco as mj
import numpy as np

from hma.world.articulation import articulated_model, joint_torques, sync
from hma.world.drive import drive_torques
from hma.world.excavator import POSES
from hma.world.physics import _STATE, _Cuda

PAYLOAD_KG = 250
DURATION = 15
_READY = np.radians(POSES["Ready"])
_RAISED = np.radians([0, -45, 95, 60])
_SIDE = np.radians([90, 0, 0, 0])


def command(t):
    if t < 0.25:
        return "Settle", _READY, 0
    if t < 2.5:
        return "Travel", _READY, min(0.8, 1.6 * (t - 0.25))
    if t < 4:
        return "Brake", _READY, max(0, 0.8 - 1.6 * (t - 2.5))
    if t < 6.5:
        return "Raise", _RAISED, 0
    if t < 12:
        return "Swing", _RAISED + _SIDE, 0
    return "Lower" if t < DURATION else "Finished", _READY + _SIDE, 0


class Cycle:
    scene = "cycle"

    def __init__(self, *, device="cuda:0", hz=256, replay=None):
        self.model = articulated_model(PAYLOAD_KG, tracks=True)
        self.data = mj.MjData(self.model)
        self.device = device
        self.trace = None
        if replay is not None:
            with np.load(replay, allow_pickle=False) as archive:
                hz = archive["hz"].item()
                self.trace = archive["frames"]
                if archive["payload_kg"].item() != PAYLOAD_KG:
                    raise ValueError("Unexpected bucket mass")
            size = self.model.nq + self.model.nv + self.model.nu
            if (
                self.trace.shape != (DURATION * hz + 1, size)
                or self.trace.dtype != np.float64
                or not np.isfinite(self.trace).all()
            ):
                raise ValueError("Invalid cycle recording")
        if type(hz) is not int or hz not in (256, 512):
            raise ValueError("Expected 256 or 512 Hz")
        self.hz = hz
        self.model.opt.timestep = 1 / hz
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
        m, d = self.model, self.data
        count = min(count, DURATION * self.hz - self.index)
        if self.trace is not None:
            self.index += count
            self._restore()
            sync(m, d)
            return
        for _ in range(count):
            _, target, speed = command(self.index / self.hz)
            d.ctrl[:4] = joint_torques(m, d, target)
            d.ctrl[4:] = drive_torques(m, d, speed, speed)
            if self._cuda is None:
                mj.mj_step(m, d)
            else:
                mj.mj_setState(m, d, self._cuda.step(1, d.ctrl), _STATE)
            self.index += 1
            if not np.isfinite(d.qpos).all() or d.time != self.index / self.hz:
                raise RuntimeError(f"Invalid dynamics at step {self.index}")
            sync(m, d)

    def record(self, path):
        if self.trace is not None:
            raise ValueError("Cannot record a replay")
        self.reset()
        d = self.data
        frames = [np.concatenate((d.qpos, d.qvel, d.ctrl))]
        while not self.finished:
            self.step()
            frames.append(np.concatenate((d.qpos, d.qvel, d.ctrl)))
        packages = ["mujoco", "numpy"]
        if self._cuda is not None:
            packages.extend(["mujoco-warp", "warp-lang"])
        with open(path, "xb") as file:
            np.savez(
                file,
                frames=frames,
                hz=self.hz,
                payload_kg=PAYLOAD_KG,
                device=self.device,
                versions=[f"{p}=={version(p)}" for p in packages],
            )
