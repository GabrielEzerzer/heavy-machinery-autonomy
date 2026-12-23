"""Interruptible relative excavation in the settled local frame."""

from collections import deque
from dataclasses import astuple

import numpy as np

from hma.extraction.control import HIGH, LOW, PATCH, Controller, Goal
from hma.extraction.feedback import WINDOW, measure, weigh
from hma.world.dig import FPS
from hma.world.memory import CELL, CURRENT, HALF, Memory
from hma.world.onboard import Onboard


def crop(view, patch, now_s):
    """Sample a regular grid in the requested region, with no heights for stale cells."""
    u, v = [(np.arange(n) + 0.5) / n for n in PATCH[:2]]
    along = patch.near_m + u[:, None] * (patch.far_m - patch.near_m)
    across = patch.side_m + (v[None, :] - 0.5) * patch.width_m
    c, s = np.cos(patch.swing_rad), np.sin(patch.swing_rad)
    indices = tuple(
        np.floor((x + HALF) / CELL).astype(int)
        for x in (along * c - across * s, along * s + across * c)
    )
    state = view["state"][indices]
    age = now_s - view["seen_s"][indices]
    current = (state == CURRENT) & (age >= 0)
    return np.stack(
        (
            np.where(current, view["height"][indices], 0),
            np.where(current, view["sigma"][indices], 0),
            np.nan_to_num(age, nan=-1),
            state,
        ),
        axis=-1,
    ).astype(np.float32)


class Attempt:
    def __init__(self):
        self.control = Controller()
        self.onboard, self.memory = Onboard(), Memory()
        self.samples = deque(maxlen=WINDOW)
        self.tick = -1
        self.goal = None
        self.events = []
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
        if self.goal and tool is not None and tool.points[:, 2].min() + self.memory.lift_m < 0.3:
            self.last_low = self.tick / FPS

    def assign(self, identifier, patch):
        if self.goal is not None:
            self.stop("replaced")
        self.before = self.memory.terrain()
        self.patch = patch
        self.start = self.tick
        self.last_low = self.tick / FPS
        self.goal = Goal(identifier, tuple(self.control.joint), astuple(patch))
        self.events.append(
            dict(tick=self.tick, goal=identifier, reason="accepted", patch=astuple(patch))
        )

    def observe(self):
        if self.goal is None:
            raise RuntimeError("No active goal")
        self.control.patch = crop(self.memory.terrain(), self.patch, self.tick / FPS)
        return self.control.observe(self.goal)

    def act(self, identifier, action):
        if self.goal is None or identifier != self.goal.identifier:
            raise ValueError("Inactive goal")
        self.command = self.control.command(action, self.goal)
        self.issued_for = identifier
        self.events.append(dict(tick=self.tick, goal=identifier, command=self.command.tolist()))
        return self.command.copy()

    def stop(self, reason):
        if self.goal is None:
            raise RuntimeError("No active goal")
        self.events.append(
            dict(
                tick=self.tick,
                goal=self.goal.identifier,
                reason=reason,
                elapsed_s=(self.tick - self.start) / FPS,
            )
        )
        self.goal = None
        joint = self.samples[-1]["joint"]
        self.command = np.r_[np.clip(joint[0], -np.pi, np.pi), np.clip(joint[1:], LOW, HIGH), 0, 0]
        self.issued_for = None
        return self.command.copy()

    def evidence(self, empty):
        if self.goal is None:
            raise RuntimeError("No active goal")
        now = self.tick / FPS
        result = measure(self.patch, self.before, self.memory.terrain(), self.last_low, now)
        load = weigh(self.samples, empty, now)
        if result["status"] == "limit":
            pass
        elif self.tool is None or self.tool.points[:, 2].min() + self.memory.lift_m < 0.4:
            result["status"] = "not_clear"
        elif not load or not load.retained:
            result["status"] = "load_unconfirmed"
        result.update(
            load_kg=load.estimate_kg if load else None,
            load_uncertainty_kg=load.uncertainty_kg if load else None,
            elapsed_s=(self.tick - self.start) / FPS,
        )
        self.events.append(dict(tick=self.tick, goal=self.goal.identifier, **result))
        return result
