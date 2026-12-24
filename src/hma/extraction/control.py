"""One second of delivered readings and issued commands. All angles are radians."""

from collections import deque

import numpy as np

from hma.machine.kinematics import JOINT_LIMITS
from hma.world.dig import FPS
from hma.world.excavator import POSES
from hma.world.sensors import vector

READY = np.radians(POSES["Ready"])[1:]
LOW, HIGH = np.array(list(JOINT_LIMITS.values())).T
ROW = 30 + 4 + 4


class Controller:
    def __init__(self):
        self.history = deque(maxlen=FPS)
        self.time = -np.inf

    def receive(self, packet, command, identifier, tick):
        source = float(packet["timestamp"][0])
        if not 0 <= source <= tick / FPS or source < self.time:
            raise ValueError("Invalid sample time")
        row = np.r_[vector(packet), command[:4], source, tick / FPS, source > self.time]
        self.history.append((row, identifier))
        self.time = source
