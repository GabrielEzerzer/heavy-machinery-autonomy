"""Seeded two-pass jobs on the tracked excavator's 20 m bed. Heights are absolute metres."""

from dataclasses import dataclass

import numpy as np

from hma.machine.kinematics import BOOM_PIVOT
from hma.world import scoring
from hma.world.dig import FPS, _target, schedule
from hma.world.material import SOILS
from hma.world.surface import CELL_SIZES, EXTENT

_SPLITS = ("train", "validation", "test")


def _centres(dx):
    if not isinstance(dx, (float, np.floating)) or dx not in CELL_SIZES:
        raise ValueError("Expected a cell size of 0.1, 0.05 or 0.025 m")
    n = round(EXTENT / dx)
    axis = (np.arange(n) + 0.5 - n / 2) * dx
    return axis[:, None], axis[None, :]


@dataclass(frozen=True)
class Scenario:
    seed: int
    split: str = "train"
    material: str = "sand"
    motion_seed: int | None = None
    sensor_seed: int | None = None

    def __post_init__(self):
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("Expected a nonnegative 32-bit integer seed")
        for seed in (self.motion_seed, self.sensor_seed):
            if seed is not None and (type(seed) is not int or not 0 <= seed < 2**32):
                raise ValueError("Expected a nonnegative 32-bit integer seed")
        if type(self.split) is not str or self.split not in _SPLITS:
            raise ValueError("Expected a train, validation or test split")
        if type(self.material) is not str or self.material not in SOILS:
            raise ValueError("Unknown soil material")

    def rng(self, stream: int) -> np.random.Generator:
        if type(stream) is not int or stream < 0:
            raise ValueError("Expected a nonnegative integer stream")
        seed = self.seed
        if stream in (2, 3) and self.motion_seed is not None:
            seed = self.motion_seed
        if stream in (10, 11) and self.sensor_seed is not None:
            seed = self.sensor_seed
        return np.random.default_rng([seed, _SPLITS.index(self.split), stream])

    def parameters(self):
        site, relief, motion = self.rng(0), self.rng(1), self.rng(2)
        return {
            **{name: value for name, value in vars(self).items() if value is not None},
            "swing_deg": site.uniform(-14, -6),
            "near_m": site.uniform(3.65, 3.95),
            "far_m": site.uniform(5.6, 5.9),
            "width_m": site.uniform(0.9, 1.2),
            "floor_m": site.uniform(-0.26, -0.21),
            "phase_x_rad": relief.uniform(0, 2 * np.pi),
            "phase_y_rad": relief.uniform(0, 2 * np.pi),
            "first_floor_m": motion.uniform(-0.115, -0.085),
            "travel_mps": motion.uniform(0.7, 0.75),
        }

    def bed(self, dx):
        x, y = _centres(dx)
        p = self.parameters()
        wave = 0.02 * np.sin(x + p["phase_x_rad"]) + 0.015 * np.cos(1.3 * y + p["phase_y_rad"])
        fade = np.clip((np.hypot(x, y) - 2.5) / 1.3, 0, 1)
        return (wave * fade**2 * (3 - 2 * fade)).astype(np.float32)

    def specification(self):
        """Surveyed job information available to a controller, independent of actual relief."""
        p = self.parameters()
        return {
            **{k: p[k] for k in ("swing_deg", "near_m", "far_m", "width_m", "floor_m")},
            "side_offset_m": float(BOOM_PIVOT[1]),
            "bank_slope": 0.4,
            "receive_above_y_m": 2.0,
            "volume_tolerance": scoring.VOLUME_TOLERANCE,
            "max_off_target": scoring.MAX_OFF_TARGET,
            "min_delivery": scoring.MIN_DELIVERY,
            "grade_tolerance_m": scoring.GRADE_TOLERANCE,
            "min_cut_fraction": scoring.MIN_CUT_FRACTION,
            "edge_tolerance_m": scoring.EDGE_TOLERANCE,
        }

    def _grade(self, dx):
        x, y = _centres(dx)
        p = self.specification()
        angle = np.radians(p["swing_deg"])
        c, s = np.cos(angle), np.sin(angle)
        reach = c * x + s * y
        side = -s * x + c * y - BOOM_PIVOT[1]
        end = np.maximum(0, np.maximum(p["near_m"] - reach, reach - p["far_m"]))
        bank = np.maximum(0, abs(side) - p["width_m"] / 2)
        return (p["floor_m"] + p["bank_slope"] * np.hypot(end, bank)).astype(np.float32)

    def masks(self, dx):
        _, y = _centres(dx)
        trench = self._grade(dx) < self.bed(dx)
        return trench, np.broadcast_to(y > self.specification()["receive_above_y_m"], trench.shape)

    def target(self, dx):
        return np.minimum(self.bed(dx), self._grade(dx))

    def commands(self, *, challenge=False):
        """Retarget each draw at the reference pitch, keeping the stage timing and dump poses."""
        p = self.parameters()
        rows, stages = schedule()
        last = {stage: i for i, stage in enumerate(stages)}
        swing = rows[:, 0]
        draw, dump = swing[last["Reach 1"]], swing[last["Swing 1"]]
        angle = np.radians(p["swing_deg"])
        start = last["Reach 1"] + 1
        swing[:start] *= angle / draw
        swing[start:] += (angle - draw) * np.clip((dump - swing[start:]) / (dump - draw), 0, 1)

        for i, floor in enumerate((p["first_floor_m"], p["floor_m"]), 1):
            reach, enter, cut, curl = (
                last[f"{stage} {i}"] for stage in ("Reach", "Enter", "Cut", "Curl")
            )
            pitch = np.degrees(rows[enter, 1:4].sum())
            distances = np.linspace(p["far_m"] - 0.2, p["near_m"] + 0.2, cut - enter + 1)
            rows[enter : cut + 1, :4] = [
                _target(p["swing_deg"], distance, floor, pitch) for distance in distances
            ]
            for a, b in ((reach, enter), (cut, curl)):
                rows[a : b + 1] = np.linspace(rows[a], rows[b], b - a + 1)
        rows[:, 4:] *= p["travel_mps"] / rows[:, 4].max()
        if challenge:
            rng = self.rng(3)
            for start in range(FPS, len(rows) - FPS, FPS):
                block = rows[start : start + FPS]
                amount = rng.uniform(-1, 1, 6) * [0.012, 0.005, 0.006, 0.02, 0.06, 0.06]
                pulse = np.sin(np.pi * np.arange(FPS)[:, None] / FPS) ** 2 * amount
                pulse[:, 4:] *= block[:, 4:] / p["travel_mps"]
                block += pulse
        return rows
