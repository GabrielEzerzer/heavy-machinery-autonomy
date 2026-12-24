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
UNREADABLE = "Expected a finite tracked state, unit quaternion and twelve pressures"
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
        q, v, pressure = (np.asarray(a, dtype=float) for a in (q, v, pressure))
        if q.shape != (21,) or v.shape != (20,) or pressure.shape != (6, 2):
            raise ValueError(UNREADABLE)
        return observe([self], [tick], q[None], v[None], pressure[None])[0]


def readable(q, v, pressure):
    """Whether each world has a finite state and a unit quaternion."""
    q, v, pressure = (np.asarray(a, dtype=float) for a in (q, v, pressure))
    finite = np.logical_and.reduce([np.isfinite(a).all(axis=1) for a in (q, v, pressure)])
    unit = np.zeros(len(q), bool)
    unit[finite] = abs((q[finite, 3:7] ** 2).sum(axis=1) - 1) <= 1e-4
    return unit


def observe(sensors, ticks, q, v, pressure):
    """Read many worlds at once. Each keeps its own clock, errors, delay and generator.
    Refuse the whole call before any clock moves if one world is out of step or invalid.
    """
    for sensor, tick in zip(sensors, ticks, strict=True):
        whole = isinstance(tick, int | np.integer) and not isinstance(tick, bool)
        if not whole or tick != sensor._tick:
            raise ValueError(f"Expected sensor tick {sensor._tick}")
    count = len(sensors)
    q, v, pressure = (np.asarray(a, dtype=float) for a in (q, v, pressure))
    pressure = pressure.reshape(count, 12)
    if not readable(q, v, pressure).all():
        raise ValueError(UNREADABLE)

    felt, noise = np.empty((count, 3)), np.zeros((count, _BIAS.size))
    rotation, bias = np.empty(9), np.zeros_like(noise)
    for i, sensor in enumerate(sensors):
        force = np.array([0.0, 0.0, 9.81])
        if sensor._previous_velocity is not None:
            force += (v[i, :3] - sensor._previous_velocity) * FPS
        sensor._previous_velocity = v[i, :3].copy()
        mj.mju_quat2Mat(rotation, q[i, 3:7])
        felt[i] = rotation.reshape(3, 3).T @ force
        if sensor._bias is not None:
            bias[i] = sensor._bias
            sensor._rng.standard_normal(out=noise[i])
    exact = np.concatenate(
        (
            q[:, 7:11],
            q[:, 11:].reshape(count, 2, ROLLERS).mean(axis=2),
            v[:, 6:10],
            v[:, 10:].reshape(count, 2, ROLLERS).mean(axis=2),
            pressure,
            v[:, 3:6],
            felt,
        ),
        axis=1,
    )
    noisy = np.rint((exact + (bias + noise * _NOISE)) / _STEP) * _STEP
    noisy[:, 12:24] = np.maximum(noisy[:, 12:24], 0)

    packets = []
    for i, sensor in enumerate(sensors):
        source = sensor._tick
        sensor._tick += 1
        if sensor._bias is None:
            sample = exact[i]
        elif sensor._pending is None:
            sample = sensor._pending = noisy[i]
        else:
            sample, sensor._pending = sensor._pending, noisy[i]
            source -= 1
        sample = sample.copy()
        packets.append(
            {
                "joint": sample[:4],
                "track": sample[4:6],
                "velocity": sample[6:12],
                "pressure": sample[12:24].reshape(6, 2),
                "gyro": sample[24:27],
                "specific_force": sample[27:],
                "timestamp": np.array([source / FPS]),
            }
        )
    return packets
