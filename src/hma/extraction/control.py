"""The controller side of the trial boundary. All angles are radians."""

from collections import deque
from dataclasses import dataclass

import numpy as np

from hma.machine.kinematics import JOINT_LIMITS
from hma.world.dig import FPS
from hma.world.excavator import POSES
from hma.world.sensors import vector

READY = np.radians(POSES["Ready"])[1:]
LOW, HIGH = np.array(list(JOINT_LIMITS.values())).T
REACH_RANGE = np.array([0.035, 0.07, 0.095])
PATCH = (8, 8, 4)
ROW = 30 + 4 + 4
SIZE = FPS * ROW + np.prod(PATCH) + 3 + 8


@dataclass(frozen=True)
class Goal:
    identifier: int
    joint: tuple[float, float, float]
    surface: tuple[float, ...] = (0.0,) * 8


class Controller:
    def __init__(self):
        self.history = deque(maxlen=FPS)
        self.time = -np.inf
        self.patch = np.zeros(PATCH, np.float32)

    def receive(self, packet, command, identifier, tick):
        source = float(packet["timestamp"][0])
        if not 0 <= source <= tick / FPS or source < self.time:
            raise ValueError("Invalid sample time")
        row = np.r_[vector(packet), command[:4], source, tick / FPS, source > self.time]
        self.history.append((row, identifier))
        self.joint = packet["joint"][1:].copy()
        self.time = source

    def observe(self, goal):
        history = np.zeros((FPS, ROW), np.float32)
        for i, (row, identifier) in enumerate(reversed(self.history)):
            history[i, :-1] = row
            history[i, -1] = identifier == goal.identifier
        error = (goal.joint - self.joint) / (1.0 if goal.surface[5] else REACH_RANGE)
        obs = np.r_[error, goal.surface, history.ravel(), self.patch.ravel()].astype(np.float32)
        if not np.isfinite(obs).all():
            raise ValueError("Invalid observation")
        return obs

    def command(self, action, goal=None):
        if np.shape(action) != (3,) or not np.isfinite(action).all() or np.max(abs(action)) > 1:
            raise ValueError("Invalid action")
        target = self.joint + action * np.array([0.04, 0.08, 0.1])
        if goal is None:
            target = np.clip(target, READY - REACH_RANGE, READY + REACH_RANGE)
        swing = 0.0 if goal is None else goal.surface[0]
        return np.r_[swing, np.clip(target, LOW, HIGH), 0.0, 0.0]
