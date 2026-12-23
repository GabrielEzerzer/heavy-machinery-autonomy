"""One second of closed-loop reaching after a short, varied setup."""

import json
from dataclasses import asdict
from time import monotonic

import gymnasium as gym
import numpy as np

from hma.extraction.control import REACH_RANGE, READY, SIZE, Controller, Goal
from hma.world.dig import FPS
from hma.world.scenario import Scenario
from hma.world.trials import Trials

SETUP = 8
SITES = (7, 19, 42)


class Reach(gym.Env):
    observation_space = gym.spaces.Box(-np.inf, np.inf, (int(SIZE),), np.float32)
    action_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)

    def __init__(self, path, deadline=np.inf, *, dx=0.1, hz=256, record=False, stage="reach"):
        self.path, self.deadline, self.record = path, deadline, record
        self.stage = stage
        self.trial_s = self.map_s = 0.0
        depth = stage == "extract"
        self.world = Trials(
            dx=dx, hz=hz, horizon=20 * FPS if depth else SETUP + FPS, camera=depth, depth=depth
        )
        self.active = False
        self.cases = iter(())

    def log(self, event, **fields):
        with (self.path / "events.jsonl").open("a") as out:
            print(json.dumps(dict(event=event, **fields), allow_nan=False), file=out)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.active:
            self.stop("reset")
        case = next(self.cases, None)
        if case is None:
            return np.zeros(int(SIZE), np.float32), {}
        return self.start_case(case)

    def start_case(self, case):
        self.case = case
        rng = np.random.default_rng(case)
        site = int(rng.choice(SITES))
        start = READY + rng.uniform(-0.2, 0.2, 3) * REACH_RANGE
        target = READY + rng.uniform(-0.85, 0.85, 3) * REACH_RANGE
        lift = self.stage != "reach" and case % 2 == 0
        if lift:
            start[0] = READY[0] + REACH_RANGE[0] * 0.7
            target[0] = READY[0] - REACH_RANGE[0] * rng.uniform(0.7, 1)
        self.goal = Goal(case, tuple(target))
        self.control = Controller()
        self.tick = 0
        self.total = 0.0
        self.active = True
        self.log(
            "start",
            goal=asdict(self.goal),
            site=site,
            setup=start.tolist(),
            exercise="lift" if lift else "reach",
        )
        (packet,) = self.world.reset([Scenario(site, sensor_seed=case)], record=self.record)
        self.control.receive(packet, np.zeros(6), None, 0)
        for _ in range(SETUP):
            self.advance(np.r_[0, start, 0, 0], None)
        self.initial = self.distance()
        return self.control.observe(self.goal), {}

    def advance(self, command, identifier):
        if monotonic() >= self.deadline:
            raise TimeoutError("Wall budget")
        (packet,) = self.execute(command)
        self.tick += 1
        self.control.receive(packet, command, identifier, self.tick)

    def execute(self, command):
        start = monotonic()
        try:
            return self.world.step([command])
        finally:
            self.trial_s += monotonic() - start

    def distance(self):
        return float(np.linalg.norm(self.goal.joint - self.control.joint))

    def step(self, action):
        before = self.distance()
        command = self.control.command(action)
        self.advance(command, self.case)
        error = self.distance()
        reward = 20 * (before - error) - error / FPS
        self.total += reward
        done = self.tick == SETUP + FPS
        self.log(
            "move",
            case=self.case,
            tick=self.tick,
            source_s=self.control.time,
            command=command.tolist(),
            joint=self.control.joint.tolist(),
            error_rad=error,
            reward=reward,
        )
        obs = self.control.observe(self.goal)
        if done:
            if self.record:
                self.world.finish()
                self.world.save_inputs(self.path / f"case-{self.case}.npz")
            self.log(
                "end",
                case=self.case,
                initial_rad=self.initial,
                final_rad=error,
                elapsed_s=FPS / FPS,
                total=self.total,
            )
            self.active = False
        return obs, reward, done, False, {}

    def stop(self, reason):
        if self.active:
            self.log("stopped", case=self.case, tick=self.tick, reason=reason)
            self.world.close(reason=reason)
            self.world.save_inputs(self.path / f"stopped-{self.case}.npz")
            self.active = False

    def close(self):
        self.world.close()
