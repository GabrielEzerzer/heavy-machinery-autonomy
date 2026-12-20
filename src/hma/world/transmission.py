"""Lossless ZX120 ports for swing, boom, arm, bucket, left and right (KA-EN200ID, pp. 4–5).
Port A expands with positive motor rotation or cylinder extension. Port B contracts.
"""

import numpy as np

from hma.hydraulics.circuit import SWING_RELIEF, SWING_TORQUE
from hma.machine.cylinders import CYLINDER_JOINTS, MAIN_RELIEF, areas, cylinder_length
from hma.world.drive import RADIUS, ROLLERS, TRACTION

LIMIT = np.array([SWING_RELIEF] + [MAIN_RELIEF] * 5)[:, None]
_SWING = SWING_TORQUE / SWING_RELIEF
_TRAVEL = TRACTION * RADIUS / MAIN_RELIEF
_PORT_SCALE = np.array(
    [
        (_SWING, _SWING),
        *(areas(name) for name in CYLINDER_JOINTS),
        (_TRAVEL, _TRAVEL),
        (_TRAVEL, _TRAVEL),
    ]
) * [1, -1]


def _cylinders(q):
    return np.array(
        [cylinder_length(name, angle) for name, angle in zip(CYLINDER_JOINTS, q[8:11], strict=True)]
    ).T


def _belts(rollers):
    return rollers.reshape(2, ROLLERS).mean(axis=1)


def lever(q) -> np.ndarray:
    """Signed derivatives of port volumes in m³/rad at the full MuJoCo pose."""
    _, slopes = _cylinders(q)
    jac = _PORT_SCALE.copy()
    jac[1:4] *= slopes[:, None]
    return jac


def volume(q) -> np.ndarray:
    """Signed coordinates in m³. Differences give swept volume, including full motor turns."""
    lengths, _ = _cylinders(q)
    return _PORT_SCALE * np.r_[q[7], lengths, _belts(q[11:])][:, None]


def rates(v) -> np.ndarray:
    """Joint and mean belt speeds in rad/s from the full MuJoCo velocity."""
    return np.r_[v[6:10], _belts(v[10:])]


def torques(jac, pressure) -> np.ndarray:
    """Actuator torques in Nm, sharing each belt's total equally among its rollers."""
    effort = (jac * pressure).sum(axis=1)
    return np.r_[effort[:4], np.repeat(effort[4:] / ROLLERS, ROLLERS)]


def targets(jac, effort) -> np.ndarray:
    """Single-port gauge pressures in Pa for four joint and two total belt torques in Nm."""
    return np.clip(np.asarray(effort)[:, None] / jac, 0, LIMIT)
