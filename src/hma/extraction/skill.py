"""Interruptible relative excavation in the settled local frame."""

from collections import deque
from dataclasses import astuple

import numpy as np

from hma.extraction.control import HIGH, LOW, PATCH, Controller, Goal
from hma.extraction.feedback import WINDOW, measure, weigh
from hma.world.clearance import Clearance
from hma.world.dig import FPS
from hma.world.excavator import Excavator
from hma.world.memory import CELL, CURRENT, HALF, Memory
from hma.world.onboard import Onboard


def crop(view, patch, now_s, before=None):
    """Measure live height relative to the original surface wherever both are trusted."""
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
    height = view["height"][indices]
    sigma = view["sigma"][indices]
    if before is not None:
        known = before["state"][indices] == CURRENT
        state = np.where(known, state, 0)
        current &= known
        height = height - before["height"][indices]
        sigma = np.hypot(sigma, before["sigma"][indices])
    return np.stack(
        (
            np.where(current, height, 0),
            np.where(current, sigma, 0),
            np.nan_to_num(age, nan=-1),
            state,
        ),
        axis=-1,
    ).astype(np.float32)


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
        if self.goal is not None:
            self.stop("replaced")
        self.before = self.memory.terrain()
        depth = patch.depth()
        margin = np.where(depth > 0, patch.overdig_m, patch.outside_m)
        self.floor = np.where(
            self.before["state"] == CURRENT,
            self.before["height"] - np.maximum(depth, 0) - margin,
            np.nan,
        )
        self.blocked = None
        self.brake = None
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
        self.control.patch = crop(self.memory.terrain(), self.patch, self.tick / FPS, self.before)
        return self.control.observe(self.goal)

    def act(self, identifier, action):
        if self.goal is None or identifier != self.goal.identifier:
            raise ValueError("Inactive goal")
        if not self.blocked:
            self.command = self.control.command(action, self.goal)
            self.nominal._place(self.command[:4])
            try:
                self.clearance.check(self.nominal.data)
            except RuntimeError:
                self.blocked = "machine_clearance"
        if self.blocked:
            if self.brake is None:
                self.brake = self.hold()
                self.events.append(dict(tick=self.tick, goal=identifier, reason=self.blocked))
            self.command = self.brake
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
        self.command = self.hold()
        self.issued_for = None
        return self.command.copy()

    def hold(self):
        joint = self.samples[-1]["joint"]
        return np.r_[np.clip(joint[0], -np.pi, np.pi), np.clip(joint[1:], LOW, HIGH), 0, 0]

    def evidence(self, empty):
        if self.goal is None:
            raise RuntimeError("No active goal")
        now = self.tick / FPS
        result = measure(self.patch, self.before, self.memory.terrain(), self.last_low, now)
        load = weigh(self.samples, empty, now)
        result["ground_status"] = result["status"]
        if self.blocked:
            result["status"] = self.blocked
        elif result["status"] != "limit":
            if self.tool is None or self.tool.points[:, 2].min() + self.memory.lift_m < 0.4:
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
