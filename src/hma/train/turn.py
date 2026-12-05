"""The turning scene: a PropScene whose machines prop on the bucket, counter-rotate their tracks to
a new heading while propped, set down and re-centre the upper structure; its six commands, sensed
heading, drive-wheel travel, pass rule and early ends, and the scripted baseline."""

from __future__ import annotations

import math

import numpy as np

from hma.hydraulics import BaseController
from hma.hydraulics.layer import JOINTS, SWING
from hma.machine.mass import GAUGE
from hma.machine.tracks import WHEEL_RADIUS, drives
from hma.train.scene import (
    CAUSES,
    CONTROL_HZ,
    EPISODE_ARRAYS,
    FRAME,
    FRAME_HIGH,
    FRAME_LOW,
    HISTORY,
    PREVIEW,
    PropScene,
    _matrices,
    _wrap,
)
from hma.train.task import RUNGS, PropPath, TurnSettings, TurnTask, draw_turn_task

ACTIONS = JOINTS + 2
TRACK_SPEED = 0.3
TRACK_DEADBAND = 0.1
TRACK_BAND_RANGE = (0.05, 0.15)
TRACK_BAND_STREAM = 14
HALF_GAUGE = GAUGE / 2
SWING_OPEN = 0.3
RECENTRE_GAIN = 2.0
RECENTRE_CAP = 0.6
RECENTRE_FLOOR = 0.3
RECENTRE_PUSH = math.radians(1.0)
RECENTRE_DONE = math.radians(0.3)
SWING_BLEND = 0.8
PROP_ONLY = ("time to go, the end term, settle pay and the centred base are built for the propping "
             "task only")
RESIDUAL_ONLY = ("keeping the track corrections to the turn is built for residual mode only: it "
                 "zeroes the policy's correction to the track commands outside the turn")
TURN_FIELDS = (
    ("track", 2, 1.0, -1.0, 1.0),
    ("yaw_rate", 1, 2.0, -10.0, 10.0),
    ("heading_to_go", 1, math.pi / 2, -2.0, 2.0),
    ("heading_reference", len(PREVIEW), math.pi / 2, -1.0, 1.0),
    ("recentre", len(PREVIEW), 1.0, 0.0, 1.0),
)
TURN_SCALE = np.concatenate([np.full(f[1], f[2]) for f in TURN_FIELDS])
TURN_FRAME = FRAME + len(TURN_SCALE)
TURN_LOW = np.tile(np.concatenate([FRAME_LOW, *[np.full(f[1], f[3]) for f in TURN_FIELDS]]),
                   HISTORY)
TURN_HIGH = np.tile(np.concatenate([FRAME_HIGH, *[np.full(f[1], f[4]) for f in TURN_FIELDS]]),
                    HISTORY)


def _heading(rot: np.ndarray) -> np.ndarray:
    return np.arctan2(rot[..., 1, 0], rot[..., 0, 0])


def belt_share(commands: np.ndarray | float,
               band: np.ndarray | float = TRACK_DEADBAND) -> np.ndarray:
    opened = np.maximum(np.abs(commands) - band, 0.0) / (1.0 - band)
    return np.sign(commands) * opened


def track_command(share: np.ndarray | float) -> np.ndarray:
    return np.sign(share) * (TRACK_DEADBAND + np.abs(share) * (1.0 - TRACK_DEADBAND))


class TurnController:
    def __init__(self, task: TurnTask, pivot: tuple[float, float, float],
                 control_hz: float = CONTROL_HZ):
        self.task = task
        self.arm = BaseController(PropPath(task, pivot), control_hz)
        rear = abs(pivot[0])
        self.reach = rear * (1.0 + rear / task.prop_x)

    def __call__(self, t: float, positions: np.ndarray, pressures: np.ndarray) -> np.ndarray:
        task = self.task
        out = np.zeros(ACTIONS)
        out[:JOINTS] = self.arm(t, positions, pressures)
        start, end = task.turn_span
        if start <= t < end:
            rate = task.heading_rate(t)
            forward = self.reach * abs(task.heading_at(t)) * abs(rate)
            out[JOINTS:] = track_command(np.array([forward - rate * HALF_GAUGE,
                                                   forward + rate * HALF_GAUGE]) / TRACK_SPEED)
            out[SWING] = -math.copysign(SWING_OPEN, task.heading)
        elif end <= t < task.recentre_span[0]:
            out[SWING] = 0.0
        elif t >= task.recentre_span[0]:
            error = -float(_wrap(np.asarray(positions[SWING], float)))
            push = float(np.clip(RECENTRE_GAIN * error, -RECENTRE_CAP, RECENTRE_CAP))
            if abs(error) > RECENTRE_PUSH:
                push = math.copysign(max(abs(push), RECENTRE_FLOOR), push)
            out[SWING] = 0.0 if abs(error) < RECENTRE_DONE else push
        return np.clip(out, -1.0, 1.0)


class TurnScene(PropScene):
    actions = ACTIONS
    frame = TURN_FRAME
    obs_low, obs_high = TURN_LOW, TURN_HIGH
    causes = (*CAUSES, "slide", "overshoot", "stray")
    episode_arrays = (*EPISODE_ARRAYS, "heading0", "heading_est", "head_total", "turn_tip",
                      "turn_started", "turn_slide", "peak_roll", "belt_heading", "stray_travel",
                      "stray_distance", "track_band", "turn_heading", "gyro_heading",
                      "swing_seen", "still_count", "still_sum", "still_moment")
    settings_type = TurnSettings

    @classmethod
    def bounds(cls, settings: TurnSettings | None = None) -> tuple[np.ndarray, np.ndarray]:
        if settings is not None and (settings.time_to_go or settings.end_term
                                     or settings.settle_pay or settings.centred_base):
            raise ValueError(PROP_ONLY)
        return cls.obs_low, cls.obs_high

    def __init__(self, n: int, rung: str = "nominal", mode: str = "residual",
                 settings: TurnSettings | None = None):
        if rung in RUNGS and RUNGS[rung].ground:
            raise ValueError("the turning task runs on level ground only, the nominal and "
                             "machines rungs; rough ground is not built for it yet")
        self.bounds(settings)
        if settings is not None and settings.tracks_in_turn and mode != "residual":
            raise ValueError(RESIDUAL_ONLY)
        super().__init__(n, rung, mode, settings)
        self._travel = self.layer._travel
        self._wheels = drives(self.model).dofs
        self.heading0 = np.zeros(n)
        self.heading_est = np.zeros(n)
        self.head_total = np.zeros(n)
        self.turn_tip = np.zeros((n, 2))
        self.turn_started = np.zeros(n, bool)
        self.turn_slide = np.zeros(n)
        self.peak_roll = np.zeros(n)
        self.belt_heading = np.zeros(n)
        self.stray_travel = np.zeros((n, 2))
        self.stray_distance = np.zeros(n)
        self.track_band = np.full((n, 2), TRACK_DEADBAND)
        self.turn_heading = np.zeros(n)
        self.gyro_heading = np.zeros(n)
        self.swing_seen = np.zeros(n)
        self.still_count = np.zeros(n, np.intp)
        self.still_sum = np.zeros(n)
        self.still_moment = np.zeros(n)

    def _draw(self, seed: int, surface) -> TurnTask:
        return draw_turn_task(seed, self.settings, self.pivot, self.period)

    def _controller(self, task: TurnTask) -> TurnController:
        return TurnController(task, self.pivot)

    def _base_rot(self) -> np.ndarray:
        return _matrices(self.data.qpos[self._base_q[:, None] + np.arange(3, 7)])

    def _begin(self, index: int) -> None:
        if RUNGS[self.rung].machines:
            rng = np.random.default_rng((self.seeds[index], TRACK_BAND_STREAM))
            self.track_band[index] = rng.uniform(*TRACK_BAND_RANGE, 2)
        else:
            self.track_band[index] = TRACK_DEADBAND
        self.heading0[index] = _heading(self._base_rot()[index])
        self.heading_est[index] = 0.0
        self.head_total[index] = 0.0
        self.turn_tip[index] = 0.0
        self.turn_started[index] = False
        self.turn_slide[index] = 0.0
        self.peak_roll[index] = 0.0
        self.belt_heading[index] = 0.0
        self.stray_travel[index] = 0.0
        self.stray_distance[index] = 0.0
        self.turn_heading[index] = 0.0
        self.gyro_heading[index] = 0.0
        self.swing_seen[index] = 0.0
        self.still_count[index] = 0
        self.still_sum[index] = 0.0
        self.still_moment[index] = 0.0

    def _sense(self, index: int, sensed, gyro: np.ndarray) -> None:
        if self.settings.fused_heading:
            self._fuse(index, sensed.positions[index, SWING], sensed.velocities[index, SWING],
                       gyro[2])
        elif self.k[index] > 0:
            self.heading_est[index] += self.period * (gyro[2] - sensed.velocities[index, SWING])

    def _fuse(self, index: int, swing: float, speed: float, yaw_rate: float) -> None:
        k = int(self.k[index])
        if k == 0:
            self.swing_seen[index] = swing
            return
        dt = self.period
        self.swing_seen[index] = (SWING_BLEND * (self.swing_seen[index] + dt * speed)
                                  + (1.0 - SWING_BLEND) * swing)
        self.gyro_heading[index] += dt * yaw_rate
        if k * dt <= self.tasks[index].turn_span[0]:
            seen = self.gyro_heading[index] - swing
            self.still_count[index] += 1
            self.still_sum[index] += seen
            self.still_moment[index] += k * seen
        n = int(self.still_count[index])
        steps = n * (n + 1) / 2
        spread = n * n * (n + 1) * (2 * n + 1) / 6 - steps * steps
        drift = ((n * self.still_moment[index] - steps * self.still_sum[index]) / spread
                 if spread > 0 else 0.0)
        offset = (self.still_sum[index] - drift * steps) / n
        self.heading_est[index] = (self.gyro_heading[index] - drift * k - offset
                                   - self.swing_seen[index])

    def _frame(self, index: int, sensed, gyro, accel, tilt) -> np.ndarray:
        task = self.tasks[index]
        t = self.k[index] * self.period
        extra = np.concatenate([self.sent[index, JOINTS:],
                                [gyro[2] - sensed.velocities[index, SWING],
                                 _wrap(task.heading - self.heading_est[index])],
                                [task.heading_at(t + ahead) for ahead in PREVIEW],
                                [float(t + ahead >= task.recentre_span[0]) for ahead in PREVIEW]])
        return np.concatenate([super()._frame(index, sensed, gyro, accel, tilt),
                               extra / TURN_SCALE])

    def _mask(self, times: np.ndarray) -> None:
        if self.settings.tracks_in_turn:
            spans = np.array([task.turn_span for task in self.tasks])
            inside = ((times >= spans[:, :1]) & (times < spans[:, 1:])).all(1)
            self.smooth[~inside, JOINTS:] = 0.0

    def _send(self, commands: np.ndarray) -> None:
        self.layer.act(commands[:, :JOINTS])
        shares = belt_share(commands[:, JOINTS:], self.track_band)
        self.data.ctrl[self._travel] = shares * TRACK_SPEED

    def _prepare(self, times: np.ndarray, commands: np.ndarray) -> None:
        tasks = self.tasks
        self._head_ref = np.array([[task.heading_at(t) for t in row]
                                   for task, row in zip(tasks, times, strict=True)])
        marks = np.array([(*task.turn_span, task.recentre_span[0]) for task in tasks])
        self._in_turn = (times >= marks[:, :1]) & (times < marks[:, 1:2])
        self._centring = times >= marks[:, 2:]
        self._turned = times >= marks[:, 1:2]
        self._goal = np.array([task.heading for task in tasks])
        self._tracked = np.zeros(self.n)
        self._distance_before = self.stray_distance.copy()
        self._over = np.zeros(self.n, bool)

    def _watch(self, step: int, rot: np.ndarray, pitch: np.ndarray, roll: np.ndarray) -> None:
        s = self.settings
        heading = _wrap(_heading(rot) - self.heading0)
        error = np.abs(heading - self._head_ref[:, step])
        self.head_total += error
        if s.hold_heading:
            turned = self._turned[:, step]
            self.turn_heading = np.where(turned, self.turn_heading, heading)
            error = np.where(turned, np.abs(self.turn_heading - self._goal)
                             + np.abs(heading - self.turn_heading), error)
        swing = np.abs(_wrap(self.data.qpos[self._swing_q]))
        self._tracked += error + np.where(self._centring[:, step], swing, 0.0)
        self.peak_roll = np.maximum(self.peak_roll, np.abs(roll))
        belts = self.data.qvel[self._wheels] * WHEEL_RADIUS
        self.belt_heading += self.dt * (belts[:, 1] - belts[:, 0]) / GAUGE
        inside = self._in_turn[:, step]
        stray = ~(inside & (pitch >= s.propped))
        self.stray_travel += np.where(stray[:, None], belts * self.dt, 0.0)
        self.stray_distance += np.where(stray, np.abs(belts).sum(1) * self.dt, 0.0)
        tip = self.data.site_xpos[self._tips, :2]
        first = inside & ~self.turn_started
        self.turn_tip[first] = tip[first]
        self.turn_started |= inside
        moved = np.linalg.norm(tip - self.turn_tip, axis=1)
        self.turn_slide = np.where(inside, np.maximum(self.turn_slide, moved), self.turn_slide)
        toward = heading * np.sign(self._goal)
        self._over |= (toward - np.abs(self._goal) > s.overshoot) | (toward < -s.overshoot)

    def _error(self, tilt_error: np.ndarray, done_steps: int) -> np.ndarray:
        stray = (self.stray_distance - self._distance_before) / GAUGE
        return tilt_error + self._tracked / max(done_steps, 1) + stray

    def _stray(self) -> np.ndarray:
        return np.abs(self.stray_travel).sum(1)

    def _ends(self) -> dict[str, np.ndarray]:
        s = self.settings
        return {"slide": self.turn_slide > s.slide_limit, "overshoot": self._over,
                "stray": self._stray() > s.stray_end}

    def _turn_reasons(self, info: dict) -> list[str]:
        s = self.settings
        checks = ((abs(info["heading_error"]) > s.heading_band,
                   f"final heading more than {math.degrees(s.heading_band):.1f} deg off the step"),
                  (info["turn_slide"] > s.turn_slide,
                   f"bucket slid more than {s.turn_slide} m during the turn"),
                  (info["peak_roll"] > s.peak_roll,
                   f"roll above {math.degrees(s.peak_roll):.0f} deg"),
                  (abs(info["heading"] - info["belt_heading"]) > s.belts,
                   f"heading more than {math.degrees(s.belts):.1f} deg from what the drive wheels "
                   "turned"),
                  (info["stray_travel"] > s.stray_pass,
                   f"tracks travelled more than {s.stray_pass} m outside the propped turn"),
                  (info["stray_distance"] > s.distance_pass,
                   f"tracks covered more than {s.distance_pass} m outside the propped turn"),
                  (abs(info["swing_left"]) > s.centred,
                   f"upper structure more than {math.degrees(s.centred):.0f} deg off the tracks"))
        return [reason for failed, reason in checks if failed]

    def reasons(self, info: dict) -> list[str]:
        return super().reasons(info) + self._turn_reasons(info)

    def outcome(self, index: int, cause: str | None, final_tilt: float, carried: float,
                speed: float, bucket_down: bool, front_down: bool) -> dict:
        info = super().outcome(index, cause, final_tilt, carried, speed, bucket_down, front_down)
        heading = float(_wrap(_heading(self._base_rot()[index]) - self.heading0[index]))
        info.update({
            "heading": heading, "heading_error": heading - self.tasks[index].heading,
            "heading_tracking": float(self.head_total[index]
                                      / max(int(self.steps_total[index]), 1)),
            "belt_heading": float(self.belt_heading[index]),
            "stray_travel": float(self._stray()[index]),
            "stray_distance": float(self.stray_distance[index]),
            "turn_slide": float(self.turn_slide[index]), "peak_roll": float(self.peak_roll[index]),
            "swing_left": float(_wrap(self.data.qpos[self._swing_q[index]])),
        })
        info["passed"] = bool(info["passed"] and not self._turn_reasons(info))
        return info


TASKS = {"prop": PropScene, "turn": TurnScene}
