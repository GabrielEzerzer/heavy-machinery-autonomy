"""A short feedback test. Only the surveyed assignment and measured joints reach the driver."""

import numpy as np

from hma.world.dig import FPS, _target
from hma.world.excavator import POSES


def interrupted(job):
    """Send an observation after each command. Stop while tipping, even if soil remains."""
    swing = job["swing_deg"]
    reach = job["far_m"] - 0.2
    near = job["near_m"] + 0.2
    middle = 0.5 * (reach + near)
    q = np.radians(POSES["Ready"])
    path = [
        (1, q),
        (3.5, _target(swing, 6.6, 0.42, 105)),
        (2.25, _target(swing, reach, -0.10, 124)),
        (1.5, _target(swing, middle, -0.10, 124)),
        (0.25, _target(swing, middle, -0.10, 124)),
        (0.25, _target(swing, middle + 0.04, -0.10, 124)),
        (1.5, _target(swing, near, -0.10, 124)),
        (1.25, _target(swing, 3.3, 0.15, 155)),
        (2, _target(swing, 3.4, 1.7, 167)),
        (4.5, _target(65, 3.4, 1.7, 167)),
    ]
    for seconds, end in path:
        for target in np.linspace(q, end, round(seconds * FPS) + 1)[1:]:
            observation = yield np.r_[target, 0, 0]
        q = end
    for _ in range(FPS):
        if abs(observation["joint"][0] - q[0]) < np.radians(3):
            break
        observation = yield np.r_[q, 0, 0]
    for target in np.linspace(q, _target(65, 5, 1.6, 90), 81)[1:]:
        observation = yield np.r_[target, 0, 0]
        if observation["joint"][1:].sum() <= np.radians(112):
            return
