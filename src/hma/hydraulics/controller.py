"""Base controllers: reference speed turned into valve openings through the nominal circuit, with
proportional feedback, tuned to the nominal machine or to the middle of the machine draw ranges.
StraightLine and Circle are bucket-tip paths that start and end at rest."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from hma.hydraulics.circuit import full_speed, valve_opening
from hma.hydraulics.params import NOMINAL, RANGES
from hma.machine import inverse_kinematics

CONTROLLER_GAIN = 0.25
CONTROLLER_LEAD = float(NOMINAL.delay[0] + NOMINAL.lag[0])
CONTROLLER_RAMP = 0.02
CENTRED_GAIN = 1.0
CENTRED_LEAD = 0.45


def _centre(name: str) -> float:
    return (RANGES[name][0] + RANGES[name][1]) / 2.0


CENTRED_LATENCY = _centre("sensor_latency")
CENTRED_DEADBAND = _centre("deadband")


def _ease(t: float, duration: float) -> float:
    s = min(max(t / duration, 0.0), 1.0)
    return s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)


@dataclass(frozen=True)
class StraightLine:
    start: tuple[float, float, float]
    end: tuple[float, float, float]
    pitch: float
    duration: float

    def __call__(self, t: float) -> tuple[np.ndarray, float]:
        s = _ease(t, self.duration)
        start = np.asarray(self.start, float)
        return start + s * (np.asarray(self.end, float) - start), self.pitch


@dataclass(frozen=True)
class Circle:
    centre: tuple[float, float, float]
    radius: float
    pitch: float
    duration: float

    def __call__(self, t: float) -> tuple[np.ndarray, float]:
        angle = 2.0 * math.pi * _ease(t, self.duration)
        centre = np.asarray(self.centre, float)
        outward = np.array([centre[0], centre[1], 0.0]) / math.hypot(centre[0], centre[1])
        offset = self.radius * (math.cos(angle) * outward + math.sin(angle) * np.array([0, 0, 1]))
        return centre + offset, self.pitch


def _wrap(angle: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sin(angle), np.cos(angle))


class BaseController:
    def __init__(self, path, control_hz: float, gain: float = CONTROLLER_GAIN,
                 lead: float = CONTROLLER_LEAD, ramp: float = CONTROLLER_RAMP):
        self.path = path
        self.period = 1.0 / control_hz
        self.gain = gain
        self.lead = lead
        self.ramp = ramp

    def reference(self, t: float) -> np.ndarray:
        position, pitch = self.path(t)
        q = inverse_kinematics(position, pitch)
        if q is None:
            raise ValueError(f"the path at t = {t:.3f} s is out of reach")
        return q

    def __call__(self, t: float, positions: np.ndarray, pressures: np.ndarray) -> np.ndarray:
        ahead = self.reference(t + self.lead)
        feedforward = _wrap(self.reference(t + self.lead + self.period) - ahead) / self.period
        positions = np.asarray(positions, float)
        error = _wrap(self.reference(t) - positions)
        speed = self.gain * error
        feedback = speed / full_speed(positions, speed)
        opening = np.sign(feedforward) * valve_opening(positions, feedforward, pressures, self.ramp)
        return np.clip(opening + feedback, -1.0, 1.0)


def across_deadband(opening: np.ndarray, deadband: float, ramp: float) -> np.ndarray:
    size = np.minimum(np.abs(opening), 1.0)
    return np.sign(opening) * (deadband * np.minimum(size / ramp, 1.0) + (1.0 - deadband) * size)


class CentredController(BaseController):
    def __init__(self, path, control_hz: float):
        super().__init__(path, control_hz, CENTRED_GAIN, CENTRED_LEAD)

    def __call__(self, t: float, positions: np.ndarray, pressures: np.ndarray) -> np.ndarray:
        ahead = self.reference(t + self.lead)
        feedforward = _wrap(self.reference(t + self.lead + self.period) - ahead) / self.period
        positions = np.asarray(positions, float)
        speed = feedforward + self.gain * _wrap(self.reference(t - CENTRED_LATENCY) - positions)
        opening = np.sign(speed) * valve_opening(positions, speed, pressures, self.ramp)
        return across_deadband(opening, CENTRED_DEADBAND, self.ramp)
