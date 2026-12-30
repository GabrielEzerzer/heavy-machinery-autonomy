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
from hma.world.faults import Failure, MachineFault, UnconfirmedLimit
from hma.world.gpu_hydraulic import Sample
from hma.world.material import SAND
from hma.world.scenario import Scenario
from hma.world.sensors import vector
from hma.world.terrain import SOIL, Terrain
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
        self.lag = wp.zeros(count, dtype=monitor.F, device="cpu")
        for name in ("shaft", "loss"):
            self.samples.numpy()[name] = pumps.AUXILIARY
        self.terrain = Terrain(model, count, 0.1, "cpu", SAND)
        self.monitor = monitor.Monitor(self.terrain)
        self.monitor.audit = monitor.Audit(self.terrain)
        self.monitor.audit.initial.fill_(np.nan)
        self.monitor.audit.stored.fill_(np.nan)
        self.force = wp.zeros((count, model.nv), dtype=float, device="cpu")
        self.sent, self.resets, self.error = [], [], None
        self.running, self.waits = None, []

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
        self.report["fault"] |= t.tool._flight.error.numpy()
        self.report["q"], self.report["v"] = d.qpos.numpy(), d.qvel.numpy()
        self.report["peak"] = t.screen.peak.numpy()
        for name in ("sin_half_tilt_sq", "longest"):
            self.report[name] = totals[name]

    def launch(self, commands, soil=()):
        """Move the soil and the machines now, as a device may before the host looks again."""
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
        oil = self.samples.view(wp.types.vector(104, monitor.F)).view(monitor.F)
        inputs += [t.tracks.loads, oil, self.monitor.totals, d.overflow]
        shape = {"dim": self.count, "block_dim": 1, "device": "cpu"}
        for _ in commands:
            wp.launch_tiled(monitor._observe, inputs=inputs, **shape)
            self.monitor.audit.observe(self.samples, self.lag, d.overflow)
        shown = getattr(self, "report", None)
        self._gather()
        kept = {name: getattr(t if name in SOIL[:2] else t.tool, name) for name in soil}
        kept = {name: array.numpy().copy() for name, array in kept.items()}
        self.report, self.running = shown, (self.report, kept)

    def collect(self):
        self.report, self.soil = self.running
        self.running = None
        return self.report

    def wait(self):
        self.waits.append(self.running is not None)
        self.running = None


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


def test_failure_cause_survives_rewording(build):
    env = build(2)
    for error, machine in [(MachineFault("limit"), True), (RuntimeError("limit"), False)]:
        env.reset({1: JOBS[1]})
        assert env.contact_peaks(0) == (0, 0)
        assert env.soil_properties is SAND and env.contact_peaks(1) == (0, 0)
        reason = env._worlds[1].fail(error)
        assert isinstance(reason, Failure) and reason.machine is machine
        assert reason.kind is type(error)
        assert reason == "limit"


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
        ("combined", "machine clearance"),
        ("bad_pose", "Outside the soil bed"),
        ("solver", "invalid state"),
        ("guard", r"soil contact on arm in worlds \[1\]"),
        ("invalid", r"Outside the soil bed.* in worlds \[1\]"),
        ("mass", r"soil mass balance in worlds \[1\]"),
        ("packet", "World 1: soil packet overflow"),
        ("outside", "World 1: soil outside bed"),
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
        elif damage == "combined":
            batch.d.overflow.numpy()[i] = CLEARANCE_BIT | (1 << 30)
        elif damage == "bad_pose":
            ground.invalid.numpy()[i] = True
            batch.d.overflow.numpy()[i] = 1 << 30
        elif damage == "solver":
            batch.d.overflow.numpy()[i] = 1 << 30
        elif damage == "guard":
            ground.screen.guard.numpy()[i] = 1
        elif damage == "invalid":
            ground.invalid.numpy()[i] = True
        elif damage == "mass":
            ground.height.numpy()[i, 10:20, 10:20] += 0.0625
        elif damage in ("packet", "outside"):
            env._worlds[i]._terrain.device = SimpleNamespace(is_cuda=True)
            ground.tool._flight.error.numpy()[i] = 2 if damage == "packet" else 3
        elif damage == "tilt":
            batch.monitor.totals.numpy()["sin_half_tilt_sq"][i] = 0.5
        else:
            batch.d.qpos.numpy()[i, 3] = 2

    env.reset({0: JOBS[0], 1: JOBS[1]})
    env.step(_targets(2, 0))
    harm(1)
    packets, faults = env.step(_targets(2, 1))
    assert list(packets) == [0] and list(faults) == [1] and re.search(reason, faults[1])
    limits = {"clearance", "guard", "invalid", "outside", "tilt"}
    assert faults[1].machine == (damage in limits)
    assert (faults[1].kind is UnconfirmedLimit) == (damage in {"combined", "bad_pose"})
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


def _drive(env, ahead, arrays=False):
    """Faults, a stop, a finish and restarts. Ahead sends each decision before reading the last."""
    env.reset({0: JOBS[0], 1: JOBS[1], 2: JOBS[2]})
    log, sent, waiting = [], False, None
    for t in range(12):
        if not sent:
            env.send(_targets(3, t))
        if waiting is not None:
            log.append(waiting())
        faults = env.receive()
        if t == 3:
            env._batch.d.overflow.numpy()[0] = CLEARANCE_BIT
        if t == 8:
            env._batch.d.qpos.numpy()[1, 3] = 2
        if t == 5:
            env.stop(2, reason="enough")
        row = env.finish(1) if t == 10 and env.active[1] else None
        state = [a.tobytes() for a in env.state()]
        log.append((t, faults, env.active.tolist(), env.tick.tolist(), state, row))
        fresh = t in (6, 9)

        def read():
            if arrays:
                live, rows = env.readings()
                packets = [{k: v[j] for k, v in rows.items()} for j in range(len(live))]
                return {i: _signals(p).tobytes() for i, p in zip(live, packets, strict=True)}
            return {i: _signals(p).tobytes() for i, p in env.packets().items()}

        sent, waiting = ahead and not fresh and t < 11, None
        if sent:
            env.send(_targets(3, t + 1))
            waiting = read
        else:
            log.append(read())
        if fresh:
            idle = np.flatnonzero(~env.active).tolist()
            packets = env.reset({i: JOBS[i] for i in idle})
            log.append({i: _signals(p).tobytes() for i, p in packets.items()})
    actions = [np.array(w._actions).tobytes() for w in env._worlds]
    return log, actions, [w._attempt for w in env._worlds], env._batch.resets


def test_sending_ahead_changes_no_packet_fault_stop_or_reset(build):
    plain, ahead = _drive(build(3), False), _drive(build(3), True)
    assert sum(bool(row[1]) for row in plain[0] if isinstance(row, tuple)) == 2
    assert repr(plain) == repr(ahead) == repr(_drive(build(3), True, arrays=True))


def test_a_decision_in_flight_refuses_everything_that_would_read_past_it(build, tmp_path):
    env = build(2)
    for early in (env.receive, env.packets):
        with pytest.raises(RuntimeError, match="first"):
            early()
    env.reset({0: JOBS[0], 1: JOBS[1]})
    env.send(_targets(2, 0))
    for call in (
        env.state,
        lambda: env.send(_targets(2, 1)),
        lambda: env.stop(0),
        lambda: env.finish(0),
        lambda: env.reset({0: JOBS[0]}),
        lambda: env.save_inputs(0, tmp_path / "early.npz"),
    ):
        with pytest.raises(RuntimeError, match="in flight"):
            call()
    assert env.receive() == {} and env.tick.tolist() == [1, 1]
    env.send(_targets(2, 1))
    with pytest.raises(RuntimeError, match="Read the packets"):
        env.receive()
    assert list(env.packets()) == [0, 1] and env.receive() == {}
    assert list(env.packets()) == [0, 1] and env.tick.tolist() == [2, 2]
    env.send(_targets(2, 2))
    env.close()
    assert not env.active.any()
    assert list(env.reset({1: JOBS[1]})) == [1] and env._batch.resets[-1] == [0, 1]
    env.send(_targets(2, 1))
    env._batch.running = None
    with pytest.raises(TypeError):
        env.close()
    assert not env.active.any()
    env.close()
    assert list(env.reset({0: JOBS[0]})) == [0]


def test_step_refuses_unread_packets_before_anything_moves(build):
    env = build(1)
    env.reset({0: JOBS[0]})
    env.send(_targets(1, 0))
    env.receive()
    with pytest.raises(RuntimeError, match="Read the packets"):
        env.step(_targets(1, 1))
    assert len(env._batch.sent) == 1 and env.tick.tolist() == [1]
    assert list(env.packets()) == [0]
    env.step(_targets(1, 1))
    assert len(env._batch.sent) == 2 and env.tick.tolist() == [2]


def _interrupt(*args):
    raise KeyboardInterrupt


@pytest.mark.parametrize("unrecorded", [False, True])
def test_an_error_in_packets_waits_for_the_decision_in_flight(build, monkeypatch, unrecorded):
    env = build(1)
    env.reset({0: JOBS[0]})
    env.send(_targets(1, 0))
    env.receive()
    env.send(_targets(1, 1))
    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(env, "_observe", _interrupt)
        if unrecorded:
            patch.setattr(env._worlds[0], "_failed", _interrupt)
        env.packets()
    assert env._batch.waits == [True] and env.active.any() == unrecorded
    env.close()
    assert list(env.reset({0: JOBS[0]})) == [0]


def _soil(terrain, i):
    arrays = terrain.height, terrain.compaction, terrain.tool.inventory, terrain.tool.particles
    return [a[i : i + 1].numpy().tobytes() for a in arrays]


def _signals(packet):
    return np.r_[packet["timestamp"], vector(packet)]


@pytest.mark.cuda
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
        if step == 80:
            assert not faults[1].machine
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


def _turns(envs, plans, soil):
    """Dig with several blocks. The device starts on the next one while the host reads the last."""
    seen = [[] for _ in envs]
    for step in range(len(plans[0][0])):
        for env, plan, log in zip(envs, plans, seen, strict=True):
            faults = {}
            if step:
                faults = env.receive()
                packets = {i: _signals(p).tobytes() for i, p in env.packets().items()}
                ground = [env.soil[name].tobytes() for name in soil]
                log.append((packets, ground, [a.tobytes() for a in env.state()], faults))
            if step == 70:
                env.stop(1)
            if step == 80:
                assert env.terrain.tool.inventory.numpy()[0, 1] > 1
                env._batch.d.qpos[:1].assign(np.full((1, 21), np.nan, np.float32))
            if faults:
                env.reset({0: Scenario(7, sensor_seed=9)})
            env.send(np.stack([rows[step] for rows in plan]), soil=soil)
    for env in envs:
        env.close()
    return seen


@pytest.mark.cuda
def test_cuda_blocks_that_take_turns_dig_as_each_does_alone():
    jobs = [[Scenario(s, sensor_seed=s) for s in pair] for pair in ((7, 19), (83, 19))]
    plans = [
        [np.concatenate([(r := job.commands())[:235:6], r[235:345:2]]) for job in pair]
        for pair in jobs
    ]

    def fresh(k):
        env = worlds.Worlds(2, dx=0.1)
        env.reset(dict(enumerate(jobs[k])))
        return env

    alone = [_turns([fresh(k)], [plans[k]], SOIL)[0] for k in range(2)]
    together = _turns([fresh(0), fresh(1)], plans, SOIL)
    assert [[step for step, row in enumerate(log) if row[3]] for log in alone] == [[80], [80]]
    for a, b in zip(alone, together, strict=True):
        for step, (one, other) in enumerate(zip(a, b, strict=True)):
            assert one == other, step
