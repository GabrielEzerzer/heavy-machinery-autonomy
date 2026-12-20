"""Constant-compliance chambers with ideal relief and zero-gauge makeup.
Positive swept volume expands a chamber. Oil supplied at a port counts negatively.
"""

from typing import NamedTuple

import numpy as np


class Sweep(NamedTuple):
    pressure: np.ndarray
    mean: np.ndarray
    relief: np.ndarray
    makeup: np.ndarray


def _state(pressure, compliance):
    p = np.asarray(pressure, dtype=float)
    c = np.broadcast_to(np.asarray(compliance, dtype=float), p.shape)
    if not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Expected finite nonnegative gauge pressures")
    if not np.isfinite(c).all() or (c <= 0).any():
        raise ValueError("Expected finite positive compliance")
    return p, c


def energy(pressure, compliance) -> float:
    p, c = _state(pressure, compliance)
    return float(np.sum(0.5 * c * p * p))


def sweep(pressure, volume, compliance, limit) -> Sweep:
    p, c = _state(pressure, compliance)
    v = np.broadcast_to(np.asarray(volume, dtype=float), p.shape)
    limit = np.broadcast_to(np.asarray(limit, dtype=float), p.shape)
    if not np.isfinite(v).all():
        raise ValueError("Expected finite swept volumes")
    if not np.isfinite(limit).all() or (limit <= 0).any() or (p > limit).any():
        raise ValueError("Expected finite positive relief limits at or above initial pressure")

    bound = np.where(v > 0, 0.0, limit)
    capacity = c * np.abs(bound - p)
    travel = np.abs(v)
    excess = np.maximum(travel - capacity, 0.0)
    end = np.where(travel >= capacity, bound, np.clip(p - v / c, 0.0, limit))
    ramp = np.divide(capacity, travel, out=np.ones_like(p), where=travel > capacity)
    mean = np.asarray(end + 0.5 * (p - end) * ramp)
    return Sweep(end, mean, np.where(v < 0, excess, 0.0), np.where(v > 0, excess, 0.0))
