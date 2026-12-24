import os
import re
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import pytest

pytest.importorskip("warp")

import warp as wp

from hma.world import monitor, pumps, worlds
from hma.world.articulation import articulated_model
from hma.world.clearance import CLEARANCE_BIT
from hma.world.gpu_hydraulic import Sample
from hma.world.material import SAND
from hma.world.scenario import Scenario
from hma.world.sensors import vector
from hma.world.terrain import Terrain
from hma.world.trials import Trials, read_inputs

READY = np.r_[Scenario(0).commands()[0, :4], 0, 0]
JOBS = [Scenario(7, sensor_seed=1), Scenario(19, sensor_seed=2), Scenario(83, sensor_seed=3)]
REPORT = np.dtype(
    [
        *[("fault", "i4"), ("q", "f4", 21), ("v", "f4", 20), ("pressure", "f8", 12)],
        *[("peak", "f4", 2), ("sin_half_tilt_sq", "f8"), ("longest", "i4")],
    ]
)


class Batch:
    """Host worlds with the real soil arrays, monitor and audit but scripted motion."""

    def __init__(self, model, count):
        self.count, self.device = count, wp.get_device("cpu")
        self.start = np.tile(model.key_qpos[0], (count, 1))
        self.d = SimpleNamespace(
            qpos=wp.array(self.start, dtype=float, device="cpu"),
            qvel=wp.zeros((count, model.nv), dtype=float, device="cpu"),
            overflow=wp.zeros(count, dtype=int, device="cpu"),
        )
        self.samples = wp.zeros(count, dtype=Sample, device="cpu")
        for name in ("shaft", "loss"):
            self.samples.numpy()[name] = pumps.AUXILIARY
        self.terrain = Terrain(model, count, 0.1, "cpu", SAND)
        self.monitor = monitor.Monitor(self.terrain)
        self.monitor.audit = monitor.Audit(self.terrain)
        self.monitor.audit.initial.fill_(np.nan)
        self.monitor.audit.stored.fill_(np.nan)
        self.force = wp.zeros((count, model.nv), dtype=float, device="cpu")
        self.sent, self.resets, self.error = [], [], None

    def reset(self, mask):
        self.resets.append(np.flatnonzero(mask).tolist())
        self.d.qpos.numpy()[mask] = self.start[mask]
        self.d.qvel.numpy()[mask] = 0
        self.d.overflow.numpy()[mask] = 0
        self.terrain.reset(mask)
        key = wp.array(np.where(mask, 0, -1), dtype=int, device="cpu")
        wp.launch(monitor._reset, self.count, [key, self.monitor.totals], device="cpu")
        self.monitor.audit.restart(self.samples, key)
        self._gather()

    def _gather(self):
        t, d, totals = self.terrain, self.d, self.monitor.totals.numpy()
        self.report = np.zeros(self.count, REPORT)
        self.report["fault"] = d.overflow.numpy() | t.screen.guard.numpy() | t.invalid.numpy()
        self.report["q"], self.report["v"] = d.qpos.numpy(), d.qvel.numpy()
        self.report["peak"] = t.screen.peak.numpy()
        for name in ("sin_half_tilt_sq", "longest"):
            self.report[name] = totals[name]

    def advance(self, commands):
        if self.error is not None:
            raise self.error
        self.sent.append(commands.copy())
        t, d = self.terrain, self.d
        d.qvel.numpy()[:, 6:10] = 0.5 * (commands[0, :, :4] - d.qpos.numpy()[:, 7:11])
        d.qpos.numpy()[:, 7:11] += d.qvel.numpy()[:, 6:10]
        t.screen.peak.numpy()[:, 0] = np.maximum(
            t.screen.peak.numpy()[:, 0], 0.02 * np.abs(d.qpos.numpy()[:, 7])
        )
        power = monitor.F(300_000)
        inputs = [monitor.F(t.dt), power, d.qpos, d.qpos, self.force, t.resistance]
        inputs += [t.tracks.loads, self.samples, self.monitor.totals, d.overflow]
        for _ in commands:
            wp.launch(monitor._observe, self.count, inputs, device="cpu")
            self.monitor.audit.observe(self.samples, d.overflow)
        self._gather()
        return self.report


@pytest.fixture
def build(monkeypatch):
    model = articulated_model(tracks=True, soil_dx=0.1)
    model.opt.timestep = 1 / 256

    def trials(count, **settings):
        return SimpleNamespace(
            **dict(dx=0.1, hz=256, ideal=False, material="sand", count=count, model=model),
            **dict(data=mj.MjData(model), scene="dig", soil=SAND, _signature="fake"),
            **dict(_active=False, _camera=None, _jobs=(), _engine=(batch := Batch(model, count))),
            **dict(_terrain=batch.terrain, **dict(settings, device="cpu")),
        )

    monkeypatch.setattr(worlds, "Trials", trials)
    return lambda count, horizon=40, **view: worlds.Worlds(count, horizon=horizon, **view)


def _targets(count, tick):
    rows = np.tile(READY, (count, 1))
    rows[:, 0] += 0.01 * np.arange(1, count + 1) * tick
    return rows


def _alone(env, job, column, steps, path):
    """Packets, score and archive of one job in a batch of one."""
    seen = [vector(env.reset({0: job})[0])]
    for t in range(steps):
        packets, faults = env.step(_targets(3, t)[[column]])
        assert not faults
        seen.append(vector(packets[0]))
    row = env.finish(0, claimed=True)
    env.save_inputs(0, path)
    return np.array(seen), row


def _same_archive(a, b):
    with np.load(a) as x, np.load(b) as y:
        assert x.files == y.files
        for name in x.files:
            np.testing.assert_array_equal(x[name], y[name])


def test_a_world_is_unchanged_by_neighbours_that_fault_finish_and_restart(build, tmp_path):
    alone, expected = _alone(build(1), JOBS[1], 1, 12, tmp_path / "alone.npz")
    env = build(3)
    env.reset({0: JOBS[0], 2: JOBS[2]})
    clock = 0

    def step():
        nonlocal clock
        rows = _targets(3, 0)
        rows[1] = _targets(3, clock)[1]
        rows[~env.active] = np.nan
        packets, faults = env.step(rows)
        if env.tick[1] or 1 in packets:
            clock += 1
        return packets, faults

    step()
    seen = [vector(env.reset({1: JOBS[1]})[1])]
    for t in range(12):
        if t == 3:
            env._batch.d.overflow.numpy()[0] = CLEARANCE_BIT
        if t == 5:
            env.reset({0: JOBS[2]})
        if t == 7:
            env.finish(2)
        if t == 9:
            env.reset({2: JOBS[0]})
        packets, faults = step()
        assert faults.keys() == ({0} if t == 3 else set())
        assert (0 in packets) == (t < 3 or t >= 5) and (2 in packets) == (t not in (7, 8))
        seen.append(vector(packets[1]))
    np.testing.assert_array_equal(seen, alone)
    assert env.tick.tolist() == [7, 12, 3]
    assert env.finish(1, claimed=True) == expected
    env.save_inputs(1, tmp_path / "world.npz")
    _same_archive(tmp_path / "alone.npz", tmp_path / "world.npz")
    config, jobs, actions, claims = read_inputs(tmp_path / "world.npz")
    assert jobs == [JOBS[1]] and config["horizon"] == 40
    assert actions.shape == (12, 1, 6) and claims.tolist() == [True]


@pytest.mark.parametrize(
    "damage, reason",
    [
        ("clearance", "machine clearance"),
        ("guard", r"soil contact on arm in worlds \[1\]"),
        ("invalid", r"Outside the soil bed.* in worlds \[1\]"),
        ("mass", r"soil mass balance in worlds \[1\]"),
        ("tilt", "tilt exceeded"),
        ("quaternion", "unit quaternion"),
    ],
)
def test_a_fault_ends_one_attempt_and_an_idle_fault_ends_none(build, damage, reason, tmp_path):
    env = build(2)
    batch, ground = env._batch, env.terrain

    def harm(i):
        if damage == "clearance":
            batch.d.overflow.numpy()[i] = CLEARANCE_BIT
        elif damage == "guard":
            ground.screen.guard.numpy()[i] = 1
        elif damage == "invalid":
            ground.invalid.numpy()[i] = True
        elif damage == "mass":
            ground.height.numpy()[i, 10:20, 10:20] += 0.0625
        elif damage == "tilt":
            batch.monitor.totals.numpy()["sin_half_tilt_sq"][i] = 0.5
        else:
            batch.d.qpos.numpy()[i, 3] = 2

    env.reset({0: JOBS[0], 1: JOBS[1]})
    env.step(_targets(2, 0))
    harm(1)
    packets, faults = env.step(_targets(2, 1))
    assert list(packets) == [0] and list(faults) == [1] and re.search(reason, faults[1])
    assert env.active.tolist() == [True, False]
    with pytest.raises(RuntimeError, match="No valid rollout"):
        env.finish(1)
    env.save_inputs(1, tmp_path / "fault.npz")
    assert len(read_inputs(tmp_path / "fault.npz")[2]) == 2
    env.step(_targets(2, 2))
    assert batch.resets[-1] == [1]
    harm(1)
    packets, faults = env.step(_targets(2, 3))
    assert list(packets) == [0] and not faults
    env.reset({1: JOBS[1]})
    packets, faults = env.step(_targets(2, 4))
    assert sorted(packets) == [0, 1] and not faults
    assert env.tick.tolist() == [5, 1]


@pytest.mark.parametrize("count", [1, 2])
def test_every_world_can_fault_in_one_decision_and_restart(build, count):
    env, jobs = build(count), dict(enumerate(JOBS[:count]))
    env.reset(jobs)
    env._batch.d.overflow.numpy()[:] = CLEARANCE_BIT
    packets, faults = env.step(_targets(count, 0))
    assert not packets and list(faults) == list(jobs) and not env.active.any()
    assert list(env.reset(jobs)) == list(jobs)
    packets, faults = env.step(_targets(count, 0))
    assert list(packets) == list(jobs) and not faults


def test_refused_calls_move_nothing(build):
    env = build(2, horizon=2)
    with pytest.raises(RuntimeError, match="Reset"):
        env.step(_targets(2, 0))
    for jobs in ({}, {2: JOBS[0]}, {-1: JOBS[0]}, {0: Scenario(7, material="clay")}, {0: None}):
        with pytest.raises(ValueError, match="scenarios"):
            env.reset(jobs)
    env.reset({0: JOBS[0], 1: JOBS[1]})
    for row in (READY * np.nan, READY + 9):
        with pytest.raises(ValueError, match="targets"):
            env.step(np.stack([READY, row]))
    with pytest.raises(ValueError, match="shape"):
        env.step(READY[None])
    assert not env._batch.sent and env.active.all()
    env.step(_targets(2, 0))
    env.reset({1: JOBS[1]})
    env.step(_targets(2, 1))
    with pytest.raises(RuntimeError, match=r"worlds \[0\]"):
        env.step(_targets(2, 2))
    assert len(env._batch.sent) == 2 and env.finish(0)["timeout"]
    env.step(_targets(2, 2))
    np.testing.assert_array_equal(env._batch.sent[-1][:, 0], np.tile(READY, (8, 1)))
    assert not env.finish(1, claimed=True)["timeout"]


@pytest.mark.parametrize("error", [RuntimeError("device"), KeyboardInterrupt()])
def test_a_shared_error_ends_every_attempt(build, error):
    env = build(2)
    env.reset({0: JOBS[0], 1: JOBS[1]})
    env._batch.error = error
    with pytest.raises(type(error)):
        env.step(_targets(2, 0))
    assert not env.active.any()
    for world in env._worlds:
        assert world._attempt["reason"] and len(world._actions) == 1
        assert world._attempt["status"] == ("failed" if error.args else "stopped")
    env._batch.error = None
    env.reset({1: JOBS[1]})
    env.step(_targets(2, 0))
    assert env._batch.resets[-1] == [0, 1]


def _soil(terrain, i):
    arrays = terrain.height, terrain.compaction, terrain.tool.inventory, terrain.tool.particles
    return [a[i : i + 1].numpy().tobytes() for a in arrays]


def _signals(packet):
    return np.r_[packet["timestamp"], vector(packet)]


@pytest.mark.skipif(os.getenv("HMA_TEST_CUDA") != "1", reason="set HMA_TEST_CUDA=1")
def test_cuda_worlds_match_single_trials_after_restarts_with_soil_cut_and_falling():
    jobs = [Scenario(s, sensor_seed=s) for s in (7, 19, 83)]
    plans = [np.concatenate([(r := job.commands())[:235:6], r[235:345:2]]) for job in jobs]
    alone = []
    for job, plan in zip(jobs, plans, strict=True):
        env = Trials(device="cuda:0", dx=0.1)
        seen = [_signals(env.reset([job])[0])]
        seen += [_signals(env.step(row[None])[0]) for row in plan]
        alone.append((np.array(seen), _soil(env._terrain, 0), env.finish()[0]))
    env = worlds.Worlds(3, dx=0.1)
    seen = [[_signals(p)] for _, p in sorted(env.reset(dict(enumerate(jobs))).items())]
    tool, last = env.terrain.tool, len(plans[0])
    for step in range(82 + last):
        if step == 68:
            assert tool.airborne.numpy()[2] > 0
            seen[2] = [_signals(env.reset({2: jobs[2]})[2])]
        if step == 80:
            assert tool.inventory.numpy()[1, 1] > 1
            env._batch.d.qpos[1:2].assign(np.full((1, 21), np.nan, np.float32))
        rows = np.stack([plans[i][min(env.tick[i], last - 1)] for i in range(3)])
        packets, faults = env.step(rows)
        assert list(faults) == ([1] if step == 80 else [])
        for i, packet in packets.items():
            seen[i].append(_signals(packet))
        if step == 81:
            seen[1] = [_signals(env.reset({1: jobs[1]})[1])]
        for i in np.flatnonzero(env.active & (env.tick == last)).tolist():
            packets, soil, row = alone[i]
            np.testing.assert_array_equal(seen[i], packets)
            assert _soil(env.terrain, i) == soil and env.finish(i) == row
            seen[i] = None
    assert seen == [None] * 3
