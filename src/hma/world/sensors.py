"""Synchronous 32 Hz encoders, port transducers and a base-origin IMU.
Bias and noise standard deviations and quantization steps are assumed in SI units.
"""

import mujoco as mj
import numpy as np

from hma.world.dig import FPS
from hma.world.drive import ROLLERS


def _channels(angle, rate, pressure, gyro, force):
    return np.repeat([angle, rate, pressure, gyro, force], [6, 6, 12, 3, 3])


_BIAS = _channels(0.0015, 0.002, 50_000, 0.003, 0.05)
_NOISE = _channels(0.0005, 0.005, 20_000, 0.002, 0.03)
_STEP = _channels(0.001, 0.002, 10_000, 0.001, 0.01)
_SCALE = np.repeat([np.pi, 30, 1, 4, 35e6, 1, 9.81], [4, 2, 4, 2, 12, 3, 3])
_SIGNALS = ("joint", "track", "velocity", "pressure", "gyro", "specific_force")


def vector(observation):
    """Scale a single packet in sensor order, omitting source time."""
    values = np.concatenate([observation[key].ravel() for key in _SIGNALS])
    return (values / _SCALE).astype(np.float32)


class Sensors:
    """One instance per reset. Hold the reset sample until the next sample arrives.
    Ideal mode removes the one-tick delay, fixed channel offsets, noise and quantization.
    """

    def __init__(self, rng: np.random.Generator, *, ideal=False):
        self._rng = rng
        self._bias = None if ideal else rng.standard_normal(_BIAS.size) * _BIAS
        self._tick = 0
        self._previous_velocity = None
        self._pending = None

    def observe(self, tick, q, v, pressure):
        """Read swing, boom, arm, bucket, left and right in rad, rad/s and Pa.
        Gyro and specific force use body axes. Assume zero acceleration at reset.
        """
        if not isinstance(tick, (int, np.integer)) or isinstance(tick, bool) or tick != self._tick:
            raise ValueError(f"Expected sensor tick {self._tick}")
        q, v, pressure = (np.asarray(a, dtype=float) for a in (q, v, pressure))
        if (
            q.shape != (21,)
            or v.shape != (20,)
            or pressure.shape != (6, 2)
            or not np.isfinite(q).all()
            or not np.isfinite(v).all()
            or not np.isfinite(pressure).all()
            or abs(q[3:7] @ q[3:7] - 1) > 1e-4
        ):
            raise ValueError(
                "Expected a finite tracked state, unit quaternion and twelve pressures"
            )

        force = np.array([0.0, 0.0, 9.81])
        if self._previous_velocity is not None:
            force += (v[:3] - self._previous_velocity) * FPS
        rotation = np.empty(9)
        mj.mju_quat2Mat(rotation, q[3:7])
        sample = np.concatenate(
            (
                q[7:11],
                q[11:].reshape(2, ROLLERS).mean(axis=1),
                v[6:10],
                v[10:].reshape(2, ROLLERS).mean(axis=1),
                pressure.ravel(),
                v[3:6],
                rotation.reshape(3, 3).T @ force,
            )
        )
        self._previous_velocity = v[:3].copy()
        self._tick += 1
        source = int(tick)
        if self._bias is not None:
            sample += self._bias + self._rng.standard_normal(sample.size) * _NOISE
            sample = np.rint(sample / _STEP) * _STEP
            sample[12:24] = np.maximum(sample[12:24], 0)
            if self._pending is None:
                self._pending = sample
            else:
                sample, self._pending = self._pending, sample
                source -= 1
        return {
            "joint": sample[:4].copy(),
            "track": sample[4:6].copy(),
            "velocity": sample[6:12].copy(),
            "pressure": sample[12:24].reshape(6, 2).copy(),
            "gyro": sample[24:27].copy(),
            "specific_force": sample[27:].copy(),
            "timestamp": np.array([source / FPS]),
        }
