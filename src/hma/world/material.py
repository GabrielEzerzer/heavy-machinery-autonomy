"""Uniform soil cases in SI units with friction angle in degrees. See docs/world.md."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Soil:
    density: float
    angle: float
    steel_friction: float
    stiffness: float
    hardening: float
    yield_pressure: float
    cohesion: float = 0.0
    adhesion: float = 0.0

    def __post_init__(self):
        if (
            not all(math.isfinite(x) for x in vars(self).values())
            or min(self.density, self.stiffness) <= 0
            or not 0 <= self.angle < 90
            or min(
                self.hardening,
                self.yield_pressure,
                self.steel_friction,
                self.cohesion,
                self.adhesion,
            )
            < 0
        ):
            raise ValueError("Invalid soil properties")

    @property
    def friction(self):
        return math.tan(math.radians(self.angle))

    @property
    def passive(self):
        return math.tan(math.radians(45 + self.angle / 2)) ** 2

    @property
    def capacity(self):
        return 0.45 * self.density


SAND = Soil(1600.0, 30, 0.5 * math.tan(math.radians(30)), 4e6, 1.5e6, 15696.0)
SOILS = {
    "sand": SAND,
    "loose-sand": Soil(1440.0, 28, 0.25, 3e6, 1.1e6, 12000.0),
    "dense-sand": Soil(1740.0, 36, 0.36, 6e6, 2.5e6, 26000.0),
    "gravel": Soil(1850.0, 39, 0.40, 7e6, 3e6, 32000.0),
    "cohesive": Soil(1700.0, 26, 0.30, 4e6, 1.6e6, 18000.0, 2500.0, 500.0),
    "clay": Soil(1760.0, 19, 0.24, 3.5e6, 1.3e6, 16000.0, 6000.0, 1500.0),
}
