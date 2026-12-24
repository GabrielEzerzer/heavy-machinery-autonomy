"""Published mass budgets, undercarriage dimensions and rigid-body mass arithmetic. docs/machine.md
gives the source or estimate behind every mass."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

OPERATING_WEIGHT = 12000.0
COUNTERWEIGHT_MASS = 2450.0
FRONT = {"boom": 1220.0, "arm": 600.0, "bucket": 400.0}
FUEL = 250.0 * 0.82
OPERATOR = 75.0
BOOM_CYLINDERS = 240.0
TRACK_CHAINS = 1540.0
TRAVEL_MOTOR = 180.0
IDLER = 100.0
ROLLER = 22.0
ROLLERS = 7
SIBLING_SPLIT = {"lower_frame": 2620.0, "swing_frame": 1240.0, "upper_rest": 2750.0}

TUMBLER = 1.44
GAUGE = 1.99
SHOE_WIDTH = 0.5
TRACK_HEIGHT = 0.79
BARREL_SHARE = 65.0 / 120.0


class Solid(NamedTuple):
    mass: float
    com: np.ndarray
    inertia: np.ndarray


def _shared() -> float:
    named = (sum(FRONT.values()) + COUNTERWEIGHT_MASS + FUEL + OPERATOR + BOOM_CYLINDERS
             + TRACK_CHAINS)
    return (OPERATING_WEIGHT - named) / sum(SIBLING_SPLIT.values())


def split(name: str) -> float:
    return SIBLING_SPLIT[name] * _shared()


def point(mass: float, at) -> Solid:
    return Solid(mass, np.asarray(at, float), np.zeros((3, 3)))


def box(mass: float, centre, half) -> Solid:
    a, b, c = np.asarray(half, float) ** 2
    return Solid(mass, np.asarray(centre, float), mass / 3.0 * np.diag([b + c, a + c, a + b]))


def ring(mass: float, centre, radius: float) -> Solid:
    r2 = radius * radius
    return Solid(mass, np.asarray(centre, float), mass * np.diag([r2 / 2, r2 / 2, r2]))


def rod(mass: float, start, end) -> Solid:
    start, end = np.asarray(start, float), np.asarray(end, float)
    d = end - start
    return Solid(mass, (start + end) / 2, mass / 12.0 * (d @ d * np.eye(3) - np.outer(d, d)))


def about(solid: Solid, at: np.ndarray) -> np.ndarray:
    d = solid.com - at
    return solid.inertia + solid.mass * (d @ d * np.eye(3) - np.outer(d, d))


def combine(parts: list[Solid]) -> Solid:
    mass = sum(p.mass for p in parts)
    com = sum(p.mass * p.com for p in parts) / mass
    return Solid(mass, com, sum(about(p, com) for p in parts))


def full_inertia(solid: Solid) -> list[float]:
    i = solid.inertia
    return [i[0, 0], i[1, 1], i[2, 2], i[0, 1], i[0, 2], i[1, 2]]
