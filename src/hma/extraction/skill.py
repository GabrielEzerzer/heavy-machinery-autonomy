"""One relative excavation assignment in the settled local frame."""

from collections import deque

import numpy as np

from hma.extraction.control import HIGH, LOW, Controller
from hma.extraction.feedback import WINDOW
from hma.world.clearance import Clearance
from hma.world.dig import FPS
from hma.world.excavator import Excavator
from hma.world.memory import CELL, CURRENT, HALF, Memory
from hma.world.onboard import Onboard


class Attempt:
    def __init__(self):
        self.control = Controller()
        self.onboard, self.memory = Onboard(), Memory()
        self.nominal = Excavator()
        self.clearance = Clearance(self.nominal.model)
        self.clearance.limit += 0.05
        self.samples = deque(maxlen=WINDOW)
        self.tick = -1
        self.goal = None
        self.command = np.zeros(6)
        self.issued_for = None

    def receive(self, packet):
        self.tick += 1
        self.samples.append(packet)
        self.control.receive(packet, self.command, self.issued_for, self.tick)
        tool, exposure = self.onboard.update(packet)
        if tool is not None:
            self.memory.touch(tool)
        if exposure is not None:
            self.memory.fuse(exposure)
        self.tool = tool
        if (
            self.goal is not None
            and tool is not None
            and tool.points[:, 2].min() + self.memory.lift_m < 0.3
        ):
            self.last_low = self.tick / FPS
            self.check_clearance(tool.points)

    def check_clearance(self, points):
        indices = np.floor((points[:, :2] + HALF) / CELL).astype(int)
        if (indices < 0).any() or (indices >= len(self.floor)).any():
            self.blocked = "outside_map"
            return
        x, y = indices.T
        low = points[:, 2] + self.memory.lift_m
        if (low < self.floor[x, y]).any():
            self.blocked = "limit"
        elif self.blocked is None and (np.isnan(self.floor[x, y]) & (low < 0.1)).any():
            self.blocked = "unknown_ground"

    def assign(self, identifier, patch):
        self.before = self.memory.terrain()
        depth = patch.depth()
        margin = np.where(depth > 0, patch.overdig_m, patch.outside_m)
        self.floor = np.where(
            self.before["state"] == CURRENT,
            self.before["height"] - np.maximum(depth, 0) - margin,
            np.nan,
        )
        self.blocked = None
        self.patch = patch
        self.start = self.tick
        self.last_low = self.tick / FPS
        self.goal = identifier

    def hold(self):
        joint = self.samples[-1]["joint"]
        return np.r_[np.clip(joint[0], -np.pi, np.pi), np.clip(joint[1:], LOW, HIGH), 0, 0]
