"""The turning scene: a PropScene whose machines prop on the bucket, counter-rotate their tracks to
a new heading while propped, set down and re-centre the upper structure; its six commands, sensed
heading, drive-wheel travel, pass rule and early ends, the scripted baseline, and scripted bases
set for the middle of the machine draws or told the machine's parameters."""

from __future__ import annotations

import math

import numpy as np

from hma.hydraulics import BaseController, Machine, ToldController
from hma.hydraulics.circuit import valve_opening
from hma.hydraulics.controller import (
    CENTRED_DEADBAND,
    CENTRED_LATENCY,
    CENTRED_LEAD,
    CONTROLLER_RAMP,
    across_deadband,
    told_command,
)
from hma.hydraulics.layer import JOINTS, SWING
from hma.machine.mass import GAUGE
from hma.machine.model import TIMESTEP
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
    _margin,
    _matrices,
    _wrap,
    conditions,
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
SWING_LEAD = 0.8
LEADS = np.array([SWING_LEAD, CENTRED_LEAD, CENTRED_LEAD, CENTRED_LEAD])
FEEDBACK_TIME = 0.5
QUIET = (1, 2, 3)
BUCKET = 3
LIFTING = 2.0e6
LIFT_PRESSURE = 15.0e6
HEADING_GAIN = 2.0
HEADING_LATE = 0.2
FILTER = 0.3
AHEAD = SWING_LEAD + CENTRED_LATENCY + 0.2
PULL = 0.9
DAMP = 0.15
PULL_CAP = min(0.45, 0.2 / AHEAD)
SETTLED = math.radians(0.7)
STILL = 0.03
FLOOR = 0.05
HISTORY_SIZE = 10
FIND_RATE = 0.2
FIND_MOVED = math.radians(1.2)
FIND_SPEED = 0.04
FIND_CAP = 0.5
FIND_LATE = SWING_LEAD + CENTRED_LATENCY + 0.3
FOUND_CAP = 0.3
STUCK = SWING_LEAD + CENTRED_LATENCY + 0.6
WIDEN = 0.07
WIDEST = 0.4
NARROW = 0.03
START_STATE = (math.nan, 0.0, math.nan, math.nan, 0.0, CENTRED_DEADBAND, math.nan, 0.0)
TOLD_START = (math.nan, 0.0)
TOLD_EXTRA = 0.2
TOLD_CAP = 0.45
TOLD_CAP_TIME = 0.3
TURN_EVENTS = 8
PROP_ONLY = "settle pay is built for the propping task only"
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


def _within(value: float, bound: float) -> tuple[bool, float]:
    return not value > bound, _margin(bound - value, bound, bound)


def turn_conditions(s: TurnSettings, info: dict) -> list[tuple[str, bool, float]]:
    return conditions(s, info) + [
        (f"final heading more than {math.degrees(s.heading_band):.1f} deg off the step",
         *_within(abs(info["heading_error"]), s.heading_band)),
        (f"bucket slid more than {s.turn_slide} m during the turn",
         *_within(info["turn_slide"], s.turn_slide)),
        (f"roll above {math.degrees(s.peak_roll):.0f} deg",
         *_within(info["peak_roll"], s.peak_roll)),
        (f"heading more than {math.degrees(s.belts):.1f} deg from what the drive wheels turned",
         *_within(abs(info["heading"] - info["belt_heading"]), s.belts)),
        (f"tracks travelled more than {s.stray_pass} m outside the propped turn",
         *_within(info["stray_travel"], s.stray_pass)),
        (f"tracks covered more than {s.distance_pass} m outside the propped turn",
         *_within(info["stray_distance"], s.distance_pass)),
        (f"upper structure more than {math.degrees(s.centred):.0f} deg off the tracks",
         *_within(abs(info["swing_left"]), s.centred)),
    ]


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


class EarlyPath:
    def __init__(self, path: PropPath, ready: float, lead: float):
        self.path, self.ready, self.squeeze = path, ready, ready / (ready - lead)

    def __call__(self, t: float) -> tuple[np.ndarray, float]:
        return self.path(max(t, min(t * self.squeeze, self.ready)))


class CentredTurnController:
    def __init__(self, task: TurnTask, pivot: tuple[float, float, float],
                 control_hz: float = CONTROL_HZ):
        self.task = task
        self.period = 1.0 / control_hz
        path = EarlyPath(PropPath(task, pivot), task.rest + task.ramp_up, CENTRED_LEAD)
        self.arm = BaseController(path, control_hz)
        self.gains = np.minimum(1.0, FEEDBACK_TIME / (LEADS + CENTRED_LATENCY + self.period))
        rear = abs(pivot[0])
        self.reach = rear * (1.0 + rear / task.prop_x)

    def joints(self, t: float, positions: np.ndarray, pressures: np.ndarray) -> np.ndarray:
        task, reference = self.task, self.arm.reference
        start, end = task.turn_span
        times = t + LEADS
        ahead = np.r_[reference(times[SWING])[SWING], reference(times[1])[1:]]
        late = times + self.period
        beyond = np.r_[reference(late[SWING])[SWING], reference(late[1])[1:]]
        feedforward = _wrap(beyond - ahead) / self.period
        positions = np.asarray(positions, float)
        pressures = np.array(pressures, float)
        gains = self.gains.copy()
        for j in QUIET:
            if start - LEADS[j] <= t < end:
                gains[j] = 0.0
        if end <= t < end + task.ramp_down:
            gains[BUCKET] = 0.0
        if t < start and pressures[1, 1] > LIFTING:
            pressures[1, 1] = max(pressures[1, 1], LIFT_PRESSURE)
        speed = feedforward + gains * _wrap(reference(t - CENTRED_LATENCY) - positions)
        opening = np.sign(speed) * valve_opening(positions, speed, pressures, CONTROLLER_RAMP)
        return across_deadband(opening, CENTRED_DEADBAND, CONTROLLER_RAMP)

    def recentre(self, t: float, history: np.ndarray, speed: float, state: np.ndarray) -> float:
        smooth, calls, begun, first, found, deadband, stuck, side = state
        smooth = FILTER * speed if math.isnan(smooth) else smooth + FILTER * (speed - smooth)
        calls += 1
        recent = _wrap(history[-int(min(calls, 5)):])
        near, slow = float(np.mean(recent[-3:])), float(np.mean(recent))
        ahead = near + AHEAD * smooth
        area = float(np.clip(-PULL * ahead - DAMP * smooth, -PULL_CAP, PULL_CAP))
        if area * near > 0.0:
            area = 0.0
        command = None
        if not found:
            if math.isnan(begun):
                begun, first = t, float(np.mean(history))
            level = FIND_RATE * (t - begun)
            if abs(first) < SETTLED:
                found = 1.0
            elif ((calls >= 5 and abs(slow - first) > FIND_MOVED) or abs(smooth) > FIND_SPEED
                  or level > FIND_CAP):
                deadband = float(np.clip(FIND_RATE * (t - begun - FIND_LATE), 0.0, FOUND_CAP))
                found = 1.0
            else:
                command = -math.copysign(level, first)
        if command is None:
            if abs(ahead) < SETTLED and abs(smooth) < STILL:
                area, stuck = 0.0, math.nan
            elif abs(slow) > SETTLED and abs(smooth) < STILL:
                area = -math.copysign(max(abs(area), FLOOR), slow)
                if math.isnan(stuck):
                    stuck = t
                if t - stuck > STUCK:
                    deadband = min(deadband + WIDEN * self.period, WIDEST)
            else:
                stuck = math.nan
            if abs(slow) > SETTLED:
                now = math.copysign(1.0, slow)
                if side and now != side:
                    deadband = max(deadband - NARROW, 0.0)
                side = now
            command = float(across_deadband(area, deadband, CONTROLLER_RAMP)) if area else 0.0
        state[:] = (smooth, calls, begun, first, found, deadband, stuck, side)
        return command

    def __call__(self, t: float, positions: np.ndarray, pressures: np.ndarray,
                 history: np.ndarray, speed: float, heading: float,
                 state: np.ndarray) -> np.ndarray:
        task = self.task
        out = np.zeros(ACTIONS)
        out[:JOINTS] = self.joints(t, positions, pressures)
        start, end = task.turn_span
        centre = task.recentre_span[0]
        if start - SWING_LEAD <= t < end - SWING_LEAD:
            out[SWING] = -math.copysign(float(across_deadband(SWING_OPEN, CENTRED_DEADBAND,
                                                              CONTROLLER_RAMP)), task.heading)
        elif t < centre:
            out[SWING] = 0.0
        else:
            out[SWING] = self.recentre(t, history, speed, state)
        if start <= t < end:
            rate = task.heading_rate(t) + HEADING_GAIN * (task.heading_at(t - HEADING_LATE)
                                                          - heading)
            forward = self.reach * abs(task.heading_at(t)) * abs(rate)
            share = np.array([forward - rate * HALF_GAUGE, forward + rate * HALF_GAUGE])
            out[JOINTS:] = track_command(np.clip(share / TRACK_SPEED, -1.0, 1.0))
        return np.clip(out, -1.0, 1.0)


class ToldTurnController:
    def __init__(self, task: TurnTask, pivot: tuple[float, float, float], machine: Machine,
                 band: np.ndarray, control_hz: float = CONTROL_HZ):
        self.task, self.machine, self.band = task, machine, np.asarray(band, float)
        self.period = 1.0 / control_hz
        dead = np.round(machine.delay / TIMESTEP) * TIMESTEP + machine.lag
        path = EarlyPath(PropPath(task, pivot), task.rest + task.ramp_up, float(dead[1:].max()))
        self.arm = ToldController(path, control_hz, machine)
        self.gains = np.minimum(self.arm.gain, FEEDBACK_TIME / (self.arm.leads + self.arm.latency
                                                                + self.period))
        self.swing_lead = float(dead[SWING])
        self.ahead = self.swing_lead + machine.sensor_latency + TOLD_EXTRA
        self.cap = min(TOLD_CAP, TOLD_CAP_TIME / self.ahead)
        rear = abs(pivot[0])
        self.reach = rear * (1.0 + rear / task.prop_x)

    def swing_command(self, area: float) -> float:
        if not area:
            return 0.0
        opening = np.zeros(JOINTS)
        opening[SWING] = area
        return float(told_command(opening, self.machine, CONTROLLER_RAMP)[SWING])

    def joints(self, t: float, positions: np.ndarray, pressures: np.ndarray) -> np.ndarray:
        task = self.task
        start, end = task.turn_span
        gains = self.gains.copy()
        for j in QUIET:
            if start - self.arm.leads[j] <= t < end:
                gains[j] = 0.0
        if end <= t < end + task.ramp_down:
            gains[BUCKET] = 0.0
        if t < start:
            pressures = np.array(pressures, float)
            if pressures[1, 1] > LIFTING:
                pressures[1, 1] = max(pressures[1, 1], LIFT_PRESSURE)
        return self.arm.track(t, positions, pressures, gains)

    def recentre(self, history: np.ndarray, speed: float, state: np.ndarray) -> float:
        smooth, calls = state
        smooth = speed if math.isnan(smooth) else smooth + FILTER * (speed - smooth)
        calls += 1
        recent = _wrap(history[-int(min(calls, 5)):])
        near, slow = float(np.mean(recent[-3:])), float(np.mean(recent))
        ahead = near + self.ahead * smooth
        area = float(np.clip(-PULL * ahead - DAMP * smooth, -self.cap, self.cap))
        if area * near > 0.0:
            area = 0.0
        if abs(ahead) < SETTLED and abs(smooth) < STILL:
            area = 0.0
        elif abs(slow) > SETTLED and abs(smooth) < STILL:
            area = -math.copysign(max(abs(area), FLOOR), slow)
        state[:] = (smooth, calls)
        return self.swing_command(area)

    def __call__(self, t: float, positions: np.ndarray, pressures: np.ndarray,
                 history: np.ndarray, speed: float, state: np.ndarray) -> np.ndarray:
        task = self.task
        out = np.zeros(ACTIONS)
        out[:JOINTS] = self.joints(t, positions, pressures)
        start, end = task.turn_span
        centre = task.recentre_span[0]
        if start <= t < end:
            rate = task.heading_rate(t)
            forward = self.reach * abs(task.heading_at(t)) * abs(rate)
            share = np.clip(np.array([forward - rate * HALF_GAUGE, forward + rate * HALF_GAUGE])
                            / TRACK_SPEED, -1.0, 1.0)
            out[JOINTS:] = np.sign(share) * (self.band + np.abs(share) * (1.0 - self.band))
        if start - self.swing_lead <= t < end - self.swing_lead:
            out[SWING] = self.swing_command(-math.copysign(SWING_OPEN, task.heading))
        elif t < centre:
            out[SWING] = 0.0
        else:
            out[SWING] = self.recentre(history, speed, state)
        return np.clip(out, -1.0, 1.0)


def track_band(seed: int, drawn: bool) -> np.ndarray:
    if not drawn:
        return np.full(2, TRACK_DEADBAND)
    return np.random.default_rng((seed, TRACK_BAND_STREAM)).uniform(*TRACK_BAND_RANGE, 2)


class TurnScene(PropScene):
    actions = ACTIONS
    frame = TURN_FRAME
    obs_low, obs_high = TURN_LOW, TURN_HIGH
    causes = (*CAUSES, "slide", "overshoot", "stray")
    episode_arrays = (*EPISODE_ARRAYS, "heading0", "heading_est", "head_total", "turn_tip",
                      "turn_started", "turn_slide", "peak_roll", "belt_heading", "stray_travel",
                      "stray_distance", "track_band", "turn_heading", "gyro_heading",
                      "swing_seen", "still_count", "still_sum", "still_moment", "heading_fused",
                      "swing_history", "swing_speed", "centred_state", "told_state")
    settings_type = TurnSettings
    events = TURN_EVENTS
    conditions = staticmethod(turn_conditions)

    @classmethod
    def bounds(cls, settings: TurnSettings | None = None) -> tuple[np.ndarray, np.ndarray]:
        settings = settings or cls.settings_type()
        if settings.settle_pay:
            raise ValueError(PROP_ONLY)
        return cls._timed(settings)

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
        self.heading_fused = np.zeros(n)
        self.swing_history = np.zeros((n, HISTORY_SIZE))
        self.swing_speed = np.zeros(n)
        self.centred_state = np.tile(START_STATE, (n, 1))
        self.told_state = np.tile(TOLD_START, (n, 1))

    def _draw(self, seed: int, surface) -> TurnTask:
        return draw_turn_task(seed, self.settings, self.pivot, self.period)

    def _controller(self, task: TurnTask, machine: Machine, filler: bool = False
                    ) -> TurnController | CentredTurnController | ToldTurnController:
        if self.settings.told_base:
            return ToldTurnController(task, self.pivot, machine,
                                      track_band(task.seed, RUNGS[self.rung].machines))
        if self.settings.calibrated_base:
            from hma.train.calibrate import calibrated

            return ToldTurnController(task, self.pivot,
                                      *calibrated(machine, RUNGS[self.rung].machines, filler))
        if self.settings.centred_base:
            return CentredTurnController(task, self.pivot)
        return TurnController(task, self.pivot)

    def baseline(self) -> np.ndarray:
        centred = self.settings.centred_base
        told = self.settings.told_base or self.settings.calibrated_base
        if not (centred or told):
            return super().baseline()
        sensed = self.layer.observe()
        out = np.zeros((self.n, self.actions))
        for i, controller in enumerate(self.controllers):
            if controller is not None and self.active[i]:
                seen = (self.k[i] * self.period, sensed.positions[i], sensed.pressures[i],
                        self.swing_history[i], self.swing_speed[i])
                out[i] = (controller(*seen, self.heading_fused[i], self.centred_state[i])
                          if centred else controller(*seen, self.told_state[i]))
        return out

    def _base_rot(self) -> np.ndarray:
        return _matrices(self.data.qpos[self._base_q[:, None] + np.arange(3, 7)])

    def _begin(self, index: int) -> None:
        self.track_band[index] = track_band(self.seeds[index], RUNGS[self.rung].machines)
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
        self.heading_fused[index] = 0.0
        self.centred_state[index] = START_STATE
        self.told_state[index] = TOLD_START

    def _sense(self, index: int, sensed, gyro: np.ndarray) -> None:
        swing, speed = sensed.positions[index, SWING], sensed.velocities[index, SWING]
        if self.settings.fused_heading or self.settings.centred_base:
            self._fuse(index, swing, speed, gyro[2])
        if (self.settings.centred_base or self.settings.told_base
                or self.settings.calibrated_base):
            if self.k[index] == 0:
                self.swing_history[index] = swing
            else:
                self.swing_history[index, :-1] = self.swing_history[index, 1:]
                self.swing_history[index, -1] = swing
            self.swing_speed[index] = speed
        if self.settings.fused_heading:
            self.heading_est[index] = self.heading_fused[index]
        elif self.k[index] > 0:
            self.heading_est[index] += self.period * (gyro[2] - speed)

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
        self.heading_fused[index] = (self.gyro_heading[index] - drift * k - offset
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
        info["passed"] = all(ok for _, ok, _ in turn_conditions(self.settings, info))
        return info


TASKS = {"prop": PropScene, "turn": TurnScene}
