"""The calibration routine: scripted test moves on a level pad, each from rest, run on the drawn
machine in a scene of its own, whose sensed readings alone go to the estimator; the told base
is then told the estimates in place of the drawn machine."""

from __future__ import annotations

import pickle
from dataclasses import replace

import mujoco
import numpy as np

from hma.hydraulics.estimate import Estimate, Move, Readings, estimate
from hma.hydraulics.params import NOMINAL, Machine
from hma.machine.model import TIMESTEP
from hma.train.scene import (
    CONTROL_HZ,
    GYRO_BIAS,
    GYRO_NOISE,
    LEVEL,
    STEEL_FRICTION,
    PropScene,
    _turn,
)
from hma.train.turn import TRACK_SPEED, belt_share, track_band

POSE = (0.0, -1.15, 1.6, 0.8)
LOWER_POSE = (0.0, -1.15, 2.4, 1.6)
RAISE_POSE = (0.0, -0.4, 0.8, 1.6)
PUSH_POSE = (0.0, -1.15, 1.9, 1.1)
FOLDED_POSE = (0.0, -0.75, 2.6, 1.6)
REST = 0.5
ONSET_RATES = (0.06, 0.12, 0.24)
ONSET_TOP = 0.32
ONSET_HOLD = 1.2
STAIRS = (0.5, 0.65)
STAIR, STAIRS_DOWN, STAIRS_AFTER = 3.0, 2.0, 2.0
OVERRUN = {1: ((0.45, 2.5), (0.6, 1.0), (0.8, 0.6)),
           2: ((0.5, 2.5), (0.7, 1.0), (1.0, 0.6)),
           3: ((0.5, 2.5), (0.7, 1.0), (1.0, 0.6))}
PUSH = ((0.7, 2.5), (0.9, 1.2), (1.0, 0.7))
BOOM_PUSH = (*PUSH, (1.0, 2.5))
TRIANGLE_AFTER = 1.5
GUARD = (np.inf, 0.35, 0.6, 0.8)
ROOM = 0.05
LEAD_SPARE = 2.0
LEAD_UNMEASURED = 1.5
LEAD_RATE = 0.05
FOLDED_REST = 1.0
TRACK_TOP, TRACK_RATE, TRACK_AFTER = 0.25, 0.01, 1.0
NOISE_STREAM = 21
ACTIONS = 6
DECISION = round(1.0 / (CONTROL_HZ * TIMESTEP))


def _segments(spec) -> np.ndarray:
    out = []
    for start, end, seconds in spec:
        n = int(round(seconds / TIMESTEP))
        out.append(np.linspace(start, end, n, endpoint=False))
    return np.concatenate(out)


def _plan(channel: int, profile: np.ndarray) -> np.ndarray:
    commands = np.zeros((-(-len(profile) // DECISION) * DECISION, ACTIONS))
    commands[:len(profile), channel] = profile
    return commands


def _triangle(top: float, ramp: float) -> np.ndarray:
    return _segments([(0, 0, REST), (0, top, ramp), (top, 0, ramp), (0, 0, TRIANGLE_AFTER)])


def routine() -> list[tuple[str, int, tuple, np.ndarray]]:
    moves = []
    for rate in ONSET_RATES:
        profile = _segments([(0, 0, REST), (0, ONSET_TOP, ONSET_TOP / rate),
                             (ONSET_TOP, ONSET_TOP, ONSET_HOLD), (0, 0, REST)])
        moves.append(("onset", 0, POSE, _plan(0, profile)))
    profile = _segments([(0, 0, REST), *((c, c, STAIR) for c in STAIRS),
                         (STAIRS[-1], 0, STAIRS_DOWN), (0, 0, STAIRS_AFTER)])
    moves.append(("stairs", 0, POSE, _plan(0, profile)))
    for joint, triangles in OVERRUN.items():
        for top, ramp in triangles:
            pose = LOWER_POSE if joint == 1 else POSE
            moves.append(("overrun", joint, pose, _plan(joint, _triangle(top, ramp))))
    for joint in OVERRUN:
        for top, ramp in BOOM_PUSH if joint == 1 else PUSH:
            pose = RAISE_POSE if joint == 1 else PUSH_POSE
            moves.append(("push", joint, pose, _plan(joint, -_triangle(top, ramp))))
    moves.append(("rest", 0, FOLDED_POSE, _plan(0, np.zeros(int(round(FOLDED_REST / TIMESTEP))))))
    profile = _segments([(0, 0, REST), (0, TRACK_TOP, TRACK_TOP / TRACK_RATE),
                         (0, 0, TRACK_AFTER)])
    for track in (0, 1):
        for sign in (1.0, -1.0):
            moves.append(("track", track, POSE, _plan(4 + track, sign * profile)))
    return moves


def duration() -> float:
    return sum(len(plan) for *_, plan in routine()) * TIMESTEP


class Pad:
    def __init__(self):
        self.scene = PropScene(1, "machines", "direct")
        self.layer = self.scene.layer
        self.scene._apply(0, LEVEL, STEEL_FRICTION[0])
        model = self.scene.model
        joints = [int(np.flatnonzero(model.jnt_qposadr == a)[0])
                  for a in np.atleast_1d(self.layer._qpos).ravel()[:4]]
        self.limits = model.jnt_range[joints].copy()

    def run(self, machine: Machine, band: np.ndarray, kind: str, joint: int, pose: tuple,
            plan: np.ndarray, bias: np.ndarray, move: int, lead: float = 0.0) -> Move:
        scene, layer, data = self.scene, self.layer, self.scene.data
        layer.reset(0, machine, np.asarray(pose, float), noise=(machine.seed, NOISE_STREAM, move))
        rng = np.random.default_rng((machine.seed, NOISE_STREAM, move))
        mujoco.mj_forward(scene.model, data)
        base_v, swing_v, swing_q = scene._base_v[0], scene._swing_v[0], scene._swing_q[0]
        travel = layer._travel[0]
        sent = plan.copy()
        n = len(plan)
        positions, velocities = np.zeros((n, 4)), np.zeros((n, 4))
        pressures, gyro, spin_sum = np.zeros((n, 4, 2)), np.zeros((n // DECISION, 3)), 0.0
        start, stopped = None, False
        guard = GUARD[joint]
        rising = plan[:, joint].sum() > 0
        for i in range(n):
            if stopped:
                sent[i] = 0.0
            layer.act(sent[i, :4][None])
            data.ctrl[travel] = belt_share(sent[i, 4:], band) * TRACK_SPEED
            layer.step()
            seen = layer.observe()
            positions[i], velocities[i] = seen.positions[0], seen.velocities[0]
            pressures[i] = seen.pressures[0]
            spin = data.qvel[base_v + 3:base_v + 6].copy()
            spin[2] += data.qvel[swing_v]
            spin_sum = spin_sum + _turn(spin[None], np.array([-data.qpos[swing_q]]))[0]
            if (i + 1) % DECISION == 0:
                gyro[i // DECISION] = (spin_sum / DECISION + bias
                                       + rng.uniform(-1.0, 1.0, 3) * GYRO_NOISE)
                spin_sum = 0.0
            if kind in ("overrun", "push"):
                start = positions[i, joint] if start is None else start
                moved = positions[i, joint] - start
                room = self.limits[joint, 1] - start if rising else start - self.limits[joint, 0]
                stopped |= (abs(moved) > guard
                            or abs(moved) + lead * abs(velocities[i, joint]) > room - ROOM)
        return Move(kind, joint, sent, positions, velocities, pressures, gyro)


def stopping_time(plan: np.ndarray, found: Move) -> float:
    cut = np.flatnonzero((plan[:, found.joint] != 0) & (found.commands[:, found.joint] == 0))
    if not len(cut) or cut[0] == 0:
        return 0.0
    travel = np.abs(found.positions[:, found.joint] - found.positions[0, found.joint])
    rate = abs(found.velocities[cut[0] - 1, found.joint])
    return (travel[cut[0]:].max() - travel[cut[0] - 1]) / rate if rate > LEAD_RATE else 0.0


_PAD: list[Pad] = []
_CACHE: dict = {}


def record(machine: Machine, band: np.ndarray) -> Readings:
    if not _PAD:
        _PAD.append(Pad())
    pad = _PAD[0]
    bias = np.random.default_rng((machine.seed, 11)).uniform(-1.0, 1.0, 3) * GYRO_BIAS
    stops, moves = np.zeros(4), []
    for move, (kind, joint, pose, plan) in enumerate(routine()):
        lead = LEAD_SPARE * stops[joint] if stops[joint] else LEAD_UNMEASURED
        found = pad.run(machine, np.asarray(band, float), kind, joint, pose, plan, bias, move,
                        lead)
        if kind in ("overrun", "push"):
            stops[joint] = max(stops[joint], stopping_time(plan, found))
        moves.append(found)
    return Readings(tuple(moves))


def told_machine(seed: int, found: Estimate) -> Machine:
    gain = found.area[:, -1]
    return replace(NOMINAL, seed=seed, delay=found.delay, lag=found.lag,
                   deadband=found.deadband, gain=gain, curve=found.area / gain[:, None],
                   spool_flow=found.spool_flow, sensor_latency=found.sensor_latency,
                   pressure_offset=found.pressure_offset)


def calibrated(machine: Machine, drawn: bool, filler: bool = False
               ) -> tuple[Machine, np.ndarray]:
    if filler:
        return replace(NOMINAL, seed=machine.seed), track_band(machine.seed, False)
    band = track_band(machine.seed, drawn)
    key = (pickle.dumps(machine), band.tobytes())
    if key not in _CACHE:
        found = estimate(record(machine, band))
        _CACHE[key] = (told_machine(machine.seed, found), found.band)
    return _CACHE[key]
