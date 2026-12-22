"""Shared-shaft acceptance on rigid ground, with independent oil and motor balances."""

import os

import mujoco as mj
import numpy as np
import pytest

from hma.world.cycle import Cycle, command
from hma.world.drive import RADIUS
from hma.world.hydraulic import COMPLIANCE, demands, track_loads
from hma.world.transmission import LIMIT, lever, targets, volume
from hma.world.viewer import _Cycle

CUDA = pytest.mark.skipif(os.environ.get("HMA_TEST_CUDA") != "1", reason="set HMA_TEST_CUDA=1")


def _balance(replay):
    hz, frames = replay.hz, replay.trace
    s = replay.oil_trace[1:]
    work = frames[1:, -14:] * np.diff(frames[:, 7:21], axis=0)
    np.testing.assert_allclose(work.sum(1), s["work"], atol=1e-10)
    flow = s["flow"].sum((1, 2))
    assert np.all(flow <= 210 / 60_000 + 1e-12)
    assert np.all(s["flow"] <= s["request"] + 1e-12)
    np.testing.assert_allclose(3000 + flow * s["rail"] / 0.85, s["shaft"])
    assert np.all(s["shaft"] <= replay.power + 1e-6)
    assert np.all(s["pressure"] <= LIMIT)
    stored = (0.5 * COMPLIANCE * replay.oil_trace["pressure"] ** 2).sum((1, 2))
    error = (s["shaft"] - s["loss"]) / hz - work.sum(1) - np.diff(stored)
    np.testing.assert_allclose(error, s["residual"], atol=1e-10)
    assert abs(error.sum()) < 0.02 * s["shaft"].sum() / hz
    net = (s["flow"] - s["bypass"] + s["makeup"] - s["relief"] - s["return_flow"]).sum(0) / hz
    inventory = COMPLIANCE * (s["pressure"][-1] - replay.oil_trace["pressure"][0])
    swept = volume(frames[-1, :21]) - volume(frames[0, :21])
    assert abs(net - inventory - swept).sum() < 1e-6
    assert s["volume_error"].sum() < 1e-6
    return work.clip(min=0).sum()


def _events(w):
    m, d, h = w.model, w.data, w.hz
    requested = w.oil_trace["command"][1:, 1:4] >= 0.99 * LIMIT[1:4]
    loaded = w.oil_trace["pressure"][1:, 1:4] >= 0.99 * LIMIT[1:4]
    slow = abs(np.diff(w.trace[:, 8:11], axis=0)) * h < 0.01
    assert not (requested & loaded & slow[:, :, None]).any()
    roller = {m.geom(f"{side}_{i}").id for side in ("left", "right") for i in range(5)}
    right = [m.geom(f"right_{i}").id for i in range(5)]
    lift = contact = None
    for i, pose in enumerate(w.trace[:, :21]):
        d.qpos[:] = pose
        mj.mj_fwdPosition(m, d)
        assert d.ncon > 0
        if lift is None and d.geom_xpos[right, 2].min() > RADIUS + 0.01:
            lift = i / h
        if contact is None and any(c.geom[1] not in roller for c in d.contact):
            contact = i / h
    w.step(12 * h)
    top = d.site("bucket_tip").xpos[2]
    w.step(3 * h)
    return lift, contact, top - d.site("bucket_tip").xpos[2]


def _run(path, device, hz, case):
    w = Cycle(
        device=device, hz=hz, hydraulic=True, near_lift=case == "over", combined=case == "mix"
    )
    w.record(path)
    replay = Cycle(hydraulic=True, replay=path)
    result = _score(replay, case)
    np.testing.assert_array_equal(replay.reading, w.reading)
    np.testing.assert_array_equal(replay.data.qpos, w.data.qpos)
    return result


def _score(replay, case):
    hz = replay.hz
    work = _balance(replay)
    lift, contact, drop = _events(replay)
    f = replay.trace
    if case == "over":
        assert 12 < lift < contact < 15
        return np.array([lift, contact])
    assert lift is None and contact is None
    assert f[int(2.5 * hz), 0] > 1 and drop > 0.5
    assert np.degrees(f[-1, 7]) == pytest.approx(90, abs=2)
    assert np.linalg.norm(f[-1, 21:24]) < 0.01
    loads = track_loads(replay.model, replay.data)
    assert loads.min() > 0 and loads.sum() == pytest.approx(12250 * 9.81, rel=0.01)
    if case == "mix":
        assert replay.oil_trace["limited"].sum() > hz
    else:
        assert np.linalg.norm(f[int(6.5 * hz), 21:24]) < 0.01
        assert np.linalg.norm(f[4 * hz, 21:24]) < 0.01
    brake = f[4 * hz, 0] - f[int(2.5 * hz), 0]
    return f[: hz + 1 : hz // 256, :11], f[-1, 3:7], brake, work


@pytest.fixture(scope="module", params=["normal", "mix", "over"])
def reference(request, tmp_path_factory):
    path = tmp_path_factory.mktemp("hydraulic") / "cpu.npz"
    return request.param, path, _run(path, "cpu", 256, request.param)


@pytest.mark.parametrize(
    "device,hz",
    [
        ("cpu", 512),
        pytest.param("cuda:0", 256, marks=CUDA),
        pytest.param("cuda:0", 512, marks=CUDA),
        pytest.param("batch", 256, marks=CUDA),
        pytest.param("batch", 512, marks=CUDA),
    ],
)
def test_device_and_rate(reference, device, hz, tmp_path):
    case, _, base = reference
    if device == "batch":
        from hma.world.batch import Batch
        from hma.world.hydraulic import SAMPLE

        w = Cycle(
            device="cpu", hz=hz, hydraulic=True, near_lift=case == "over", combined=case == "mix"
        )
        batch = Batch(w.model, 1)
        w.trace = np.empty((15 * hz + 1, 55))
        w.oil_trace = np.empty(len(w.trace), dtype=SAMPLE)
        for i in range(len(w.trace)):
            if i:
                _, q, speed = command((i - 1) / hz, w.combined)
                batch.run(np.r_[q, speed, speed][None, None, :])
            q, v, ctrl, oil = batch.snapshot()
            w.trace[i] = np.concatenate((q[0], v[0], ctrl[0]))
            w.oil_trace[i] = oil[0]
        result = _score(w, case)
    else:
        result = _run(tmp_path / "cycle.npz", device, hz, case)
    if case == "over":
        np.testing.assert_allclose(result, base, rtol=0, atol=0.1)
        return
    q, attitude, brake, work = result
    assert np.linalg.norm(q[:, :3] - base[0][:, :3], axis=1).max() < 0.02
    assert np.abs(q[:, 7:] - base[0][:, 7:]).max() < np.radians(1)
    assert abs(attitude @ base[1]) > np.cos(np.radians(1))
    assert abs(brake - base[2]) < 0.05
    assert work == pytest.approx(base[3], rel=0.1)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=CUDA)])
def test_pressure_commands_repeat_after_reset_and_independent_world_steps(device):
    a = Cycle(hydraulic=True, device=device, combined=True)
    b = Cycle(hydraulic=True, device=device)
    b.step(40)
    b.reset()
    for _ in range(256):
        a.step()
        b.drive(None, None, None, valves=a.reading["command"])

    def compare():
        if device == "cpu":
            np.testing.assert_array_equal(a.data.qpos, b.data.qpos)
            np.testing.assert_array_equal(a.reading, b.reading)
        else:
            np.testing.assert_allclose(a.data.qpos, b.data.qpos, atol=1e-4, rtol=0)
            np.testing.assert_allclose(a.reading["pressure"], b.reading["pressure"], atol=50_000)

    compare()
    a.reset()
    a.step(256)
    compare()
    with pytest.raises(ValueError):
        b.drive(None, None, None, valves=LIMIT * np.ones((6, 2)) + 1)


def test_invalid_track_speeds_do_not_move_the_machine():
    w = Cycle(device="cpu", hydraulic=True)
    for speed in [np.inf, -np.inf, np.nan]:
        with pytest.raises(ValueError, match="finite track speeds"):
            w.drive(command(0)[1], speed, 0)
        assert w.index == 0


@pytest.mark.parametrize("face", [0, 1])
def test_tiny_pressure_request_at_speed_is_close_to_free_coasting(face):
    w = Cycle(device="cpu", hydraulic=True)
    target = command(0)[1]
    for speed, count in ((1, 256), (None, 32)):
        for _ in range(count):
            w.drive(target, speed, speed)
    initial = w.data.qvel[0]
    valves = w.reading["command"].copy()
    valves[4:, face] = 1.0
    for _ in range(64):
        w.drive(None, None, None, valves=valves)
        assert abs(w.data.ctrl[4:]).max() < 1
    assert w.data.qvel[0] == pytest.approx(initial, abs=0.005)


def test_repeated_reversals_balance_pressure_work_at_actual_displacements():
    w = Cycle(device="cpu", hydraulic=True)
    shaft = error = 0
    for i in range(512):
        valves = np.zeros((6, 2))
        valves[:, i // 64 % 2] = 20e6
        w.drive(None, None, None, valves=valves)
        shaft += w.reading["shaft"] / w.hz
        error += w.reading["residual"]
        assert w.reading["loss"] >= 0
    assert abs(error) < 0.02 * shaft


def test_starved_turn_reprices_supply_after_curtailment():
    totals = []
    for hz in (256, 512):
        w = Cycle(device="cpu", hydraulic=True, power=15_000, hz=hz)
        work = rail = 0
        for _ in range(3 * hz):
            w.drive(command(1, True)[1], 1.25, -1.25)
            work += w.reading["work"]
            rail += w.reading["rail"] / hz
            assert w.reading["shaft"] <= 15_000 + 1e-6
        totals.append([work, rail])
    np.testing.assert_allclose(totals[0], totals[1], rtol=0.01)


@pytest.mark.parametrize("hz", [256, 512])
def test_pulsed_travel_cannot_draw_work_from_bypassed_oil(hz):
    w = Cycle(device="cpu", hydraulic=True, hz=hz, power=6000)
    w.data.qvel[0] = 0.8
    w.data.qvel[10:] = 0.8 / RADIUS
    valves = np.zeros((6, 2))
    error = shaft = 0
    for i in range(hz):
        valves[4:, 0] = 0 if i % 2 else 34.3e6
        w.drive(None, None, None, valves=valves)
        s = w.reading
        error += s["residual"]
        shaft += s["shaft"] / hz
        assert s["bypass"].sum() < 1e-10
        if i == 0:
            assert s["limited"] and s["shaft"] == pytest.approx(6000)
    assert abs(error) < 0.02 * shaft


def test_priority_leaves_a_feasible_rail_for_the_other_ports():
    priority = np.zeros((6, 2), bool)
    priority[1, 0] = True
    w = Cycle(device="cpu", hydraulic=True, priority=priority)
    s = w.reading
    p = s["pressure"]
    p.fill(0)
    p[1, 0], p[4, 0] = 10e6, 15e6
    s["stored"] = 0.5 * (COMPLIANCE * p**2).sum()
    valves = p.copy()
    valves[1, 0] += 165 / 60000 * 0.012 / COMPLIANCE[1, 0]
    valves[4, 0] += 105 / 60000 * 0.012 / COMPLIANCE[4, 0]
    w.oil.apply(w.data, command=valves)
    w.oil.settle(w.data)
    assert s["limited"] and s["shaft"] == pytest.approx(65_000)
    assert s["flow"][1, 0] * 60000 == pytest.approx(165)
    assert s["rail"] - p[4, 0] == pytest.approx(600_000, abs=200)
    assert s["bypass"].sum() == 0
    assert abs(s["residual"]) < 1e-8


def test_unexpected_compression_above_supply_diverts_the_inlet_to_tank():
    w = Cycle(device="cpu", hydraulic=True)
    valves = np.zeros((6, 2))
    valves[0, 0] = 10e6
    w.oil.apply(w.data, command=valves)
    w.data.qpos[7] -= 0.02
    w.oil.settle(w.data)
    s = w.reading
    assert s["pressure"][0, 0] > s["rail"]
    assert s["bypass"][0, 0] == s["flow"][0, 0] > 0
    assert s["volume_error"] < 1e-12


def test_bucket_at_curl_stop_holds_pressure_without_flow():
    w = Cycle(device="cpu", hydraulic=True)
    ready = command(0)[1]
    for _ in range(4 * w.hz):
        effort = demands(w.model, w.data, ready, 0, 0)
        valves = targets(lever(w.data.qpos), effort)
        valves[3] = [34.3e6, 0]
        w.drive(None, None, None, valves=valves)
    assert np.degrees(w.data.qpos[10]) == pytest.approx(143, abs=0.2)
    assert abs(w.data.qvel[9]) < 0.001
    assert w.reading["pressure"][3, 0] == pytest.approx(34.3e6)
    assert w.reading["flow"][3].sum() < 1e-8
    assert w.reading["shaft"] == pytest.approx(3000, abs=1)


def test_competing_flow_slows_travel_and_recovers():
    def run(power=65_000, priority=None):
        w = Cycle(hydraulic=True, device="cpu", combined=True, power=power, priority=priority)
        flow = np.zeros(6)
        for _ in range(384):
            w.step()
            flow += w.reading["flow"].sum(1)
            assert w.reading["shaft"] <= power + 1e-6
        x, angle = w.data.qpos[[0, 8]]
        w.step(512)
        assert not w.reading["limited"]
        assert np.degrees(w.data.qpos[8]) == pytest.approx(-45, abs=0.1)
        return x, angle, flow

    priority = np.zeros((6, 2), dtype=bool)
    priority[1] = True
    rated, weak, first = run(), run(40_000), run(priority=priority)
    assert weak[0] < rated[0] and weak[2][4] < rated[2][4]
    assert first[1] < rated[1] and first[2][1] > rated[2][1]
    assert first[0] < rated[0] and first[2][4] < rated[2][4]


@pytest.mark.parametrize("turn", [False, True])
def test_travel_alone_paired_and_simultaneous(turn):
    w = Cycle(device="cpu", hydraulic=True)
    ready = command(0)[1]

    def run(raise_arm, swing):
        w.reset()
        travel_flow = 0
        for i in range(384):
            _, goal, speed = command(i / w.hz, combined=True)
            target = goal.copy()
            if not raise_arm:
                target[1:] = ready[1:]
            if not swing:
                target[0] = 0
            w.drive(target, -speed if turn else speed, speed)
            travel_flow += w.reading["flow"][4:].sum() / w.hz
        assert track_loads(w.model, w.data).min() > 0
        return w.data.qvel[5] if turn else w.data.qpos[0], travel_flow

    travel = run(False, False)
    combined = run(True, True)
    assert 0 < combined[0] < travel[0]
    assert 0 < combined[1] < travel[1]
    if not turn:
        assert combined[0] < run(True, False)[0] < travel[0]
        assert combined[0] < run(False, True)[0] < travel[0]


@pytest.mark.parametrize("hz", [256, 512])
def test_rapid_valve_reversals_balance_work_and_chamber_volume(hz):
    w = Cycle(device="cpu", hydraulic=True, hz=hz)
    for interval in (1, 2, hz // 32):
        w.reset()
        frames = [np.r_[w.data.qpos, w.data.qvel, w.data.ctrl]]
        samples = [w.reading.copy()]
        for i in range(hz // 2):
            valves = np.zeros((6, 2))
            valves[:, i // interval % 2] = LIMIT[:, 0]
            w.drive(None, None, None, valves=valves)
            samples.append(w.reading.copy())
            frames.append(np.r_[w.data.qpos, w.data.qvel, w.data.ctrl])
        w.trace = np.asarray(frames)
        w.oil_trace = np.asarray(samples)
        assert _balance(w) > 0
        assert w.oil_trace["limited"].any()
        w.trace = w.oil_trace = None


def test_track_coast_brake_and_reverse():
    w = Cycle(hydraulic=True, device="cpu")
    target = command(0)[1]
    for speed in (1, None, 0, -1):
        for _ in range(256):
            w.drive(target, speed, speed)
        assert w.data.qvel[0] == pytest.approx(1 if speed is None else speed, abs=0.02)
        if speed is None:
            assert not w.data.ctrl[4:].any()


def test_pressure_display_and_replay_checks(reference, monkeypatch, tmp_path):
    case, path, _ = reference
    w = Cycle(hydraulic=True, replay=path)
    view = _Cycle(w)
    w.step(w.hz)
    outputs = []
    monkeypatch.setattr(view, "panel", lambda *a: None)
    monkeypatch.setattr(mj, "mjr_overlay", lambda *a: outputs.append(a[3] + a[4]))
    view.toolbar(None, None, None)
    assert "Replay" in outputs[0]
    assert f"{w.reading['shaft'] / 1000:.1f} kW" in outputs[-1]
    assert f"{w.reading['flow'].sum() * 60000:.0f} L/min" in outputs[-1]
    assert w.combined == (case == "mix")
    with pytest.raises(ValueError, match="scene"):
        Cycle(replay=path)
    with np.load(path) as a:
        fields = dict(a)
    fields["oil"]["pressure"][1, 0, 0] = 34e6
    invalid = tmp_path / "invalid.npz"
    np.savez(invalid, **fields)
    with pytest.raises(ValueError, match="hydraulic recording"):
        Cycle(hydraulic=True, replay=invalid)


def test_replay_checks_hydraulic_balance(reference, tmp_path):
    with np.load(reference[1]) as archive:
        fields = dict(archive)
    path = tmp_path / "edited.npz"
    for name, tick, delta in (
        ("work", 256, 1000),
        ("stored", 256, 1000),
        ("residual", 256, 1000),
        ("stored", 0, 1000),
        ("work", 0, 1000),
        ("volume_error", 256, -1e-7),
        ("volume_error", slice(256, 258), 6e-7),
        ("makeup", (256, 0, 0), 2e-6 * fields["hz"]),
    ):
        oil = fields["oil"].copy()
        oil[name][tick] += delta
        np.savez(path, **dict(fields, oil=oil))
        with pytest.raises(ValueError, match="hydraulic recording"):
            Cycle(hydraulic=True, replay=path)

    oil = fields["oil"]
    extra_loss = 0.05 * oil["shaft"]
    oil["loss"] += extra_loss
    oil["residual"] -= extra_loss / fields["hz"]
    np.savez(path, **fields)
    with pytest.warns(RuntimeWarning, match="exceeds 2%.*at tick"):
        replay = Cycle(hydraulic=True, replay=path)
    np.testing.assert_array_equal(replay.oil_trace, oil)
