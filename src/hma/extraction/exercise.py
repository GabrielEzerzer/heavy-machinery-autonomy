"""A parked attempt with a pre-dig reference and an empty weighing pose.

One block mixes an above-ground reach, a lift and a whole extraction.
The policy controls every movement after assignment. At the end the
last target is held for one second to collect a quiet pressure window.
"""

from dataclasses import astuple
from time import monotonic

import numpy as np

from hma.extraction.control import READY
from hma.extraction.feedback import Patch, weigh
from hma.extraction.reach import FPS, SITES, Reach
from hma.extraction.skill import Attempt
from hma.world.dig import _target
from hma.world.scenario import Scenario

DECISIONS = 12 * FPS


def assignment(spec):
    return Patch(
        np.radians(spec["swing_deg"]),
        spec["near_m"],
        spec["far_m"],
        spec["side_offset_m"],
        spec["width_m"],
        -spec["floor_m"],
        spec["grade_tolerance_m"],
        spec["grade_tolerance_m"],
    )


def setup(swing, rng):
    ready = np.r_[0, READY, 0, 0]
    carry = np.r_[_target(swing, rng.uniform(3.35, 3.55), rng.uniform(1.6, 1.8), 167), 0, 0]
    return np.vstack(
        (np.tile(ready, (FPS, 1)), np.linspace(ready, carry, 3 * FPS), np.tile(carry, (FPS, 1)))
    )


def reward(result):
    if result["status"] in ("limit", "machine_clearance"):
        return -1.0
    if result["status"] != "measurable":
        return 0.0
    return max(0.0, result["relative_progress"] - result["uncertainty_m3"] / result["requested_m3"])


class Exercises(Reach):
    def start_case(self, case):
        self.extracting = isinstance(case, tuple)
        if not self.extracting:
            return super().start_case(case)
        self.case, site = case
        if site not in SITES:
            raise ValueError("Use a development site")
        job = Scenario(site, sensor_seed=self.case)
        spec = job.specification()
        patch = assignment(spec)
        self.driver = Attempt()
        self.tick = self.moves = 0
        self.active = True
        self.log("start", case=self.case, site=site, patch=astuple(patch), exercise="extract")
        (packet,) = self.world.reset([job], record=self.record)
        self.driver.receive(packet)
        for command in setup(spec["swing_deg"], np.random.default_rng(self.case)):
            self.driver.command = command
            self.advance_cut(command)
        self.driver.assign(self.case, patch)
        self.empty = tuple(self.driver.samples)
        tool = self.driver.tool
        if (
            tool is None
            or tool.points[:, 2].min() + self.driver.memory.lift_m < 0.4
            or not weigh(self.empty, self.empty, self.tick / FPS)
        ):
            raise RuntimeError("No quiet empty calibration")
        self.log("assigned", case=self.case, tick=self.tick, reference=self.driver.goal.joint)
        return self.observe(), {}

    def observe(self):
        start = monotonic()
        obs = self.driver.observe()
        self.map_s += monotonic() - start
        return obs

    def advance_cut(self, command):
        if monotonic() >= self.deadline:
            raise TimeoutError("Wall budget")
        (packet,) = self.execute(command)
        self.tick += 1
        start = monotonic()
        self.driver.receive(packet)
        self.map_s += monotonic() - start

    def step(self, action):
        if not self.extracting:
            return super().step(action)
        command = self.driver.act(self.case, action)
        self.advance_cut(command)
        self.moves += 1
        self.log(
            "move",
            case=self.case,
            tick=self.tick,
            source_s=self.driver.control.time,
            command=command.tolist(),
            joint=self.driver.control.joint.tolist(),
            blocked=self.driver.blocked,
        )
        done = self.moves == DECISIONS
        value = 0.0
        if done:
            for _ in range(FPS):
                self.advance_cut(command)
            self.result = self.driver.evidence(self.empty)
            value = reward(self.result)
            self.driver.stop("horizon")
            if self.record:
                self.world.finish()
            else:
                self.world.close(reason="exercise horizon")
            self.world.save_inputs(self.path / f"case-{self.case}.npz")
            self.log("end", case=self.case, **self.result, total=value)
            self.active = False
        obs = np.zeros(self.observation_space.shape, np.float32) if done else self.observe()
        return obs, value, done, False, {}
