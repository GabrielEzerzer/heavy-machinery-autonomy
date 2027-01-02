"""State evidence for arbitrary drivers and independent checks of individual damaged channels."""

import json
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from hma.world.dig import FPS, Dig
from hma.world.scenario import Scenario
from hma.world.verify import _balanced_transfers, _flight, _impacts, verify

pytest.importorskip("warp")

from hma.world.qualify import _cases
from hma.world.trials import Trials, read_inputs
from test_world_trials import signed


@pytest.fixture(scope="module")
def trace(tmp_path_factory):
    path = tmp_path_factory.mktemp("record") / "hold.npz"
    env = Trials(dx=0.1, horizon=10)
    job = Scenario(83, "validation")
    env.reset([job], record=True)
    for action in job.commands()[:10]:
        action[0] -= 0.02
        env.step([action])
    env.finish(claimed=[True])
    env.save_inputs(path)
    return path


def test_replay_reads_the_lip_spacing_from_the_recording(trace, tmp_path):
    with np.load(trace) as archive:
        data = dict(archive)
    assert data.pop("w0_lip_samples").item() == 64
    old = tmp_path / "old.npz"
    np.savez(old, **data)
    assert not verify(old)["failures"]
    bad = tmp_path / "invalid.npz"
    np.savez(bad, **data, w0_lip_samples=32)
    with pytest.raises(ValueError, match="lip sample count"):
        verify(bad)


def test_unscheduled_driver_preserves_false_finish(trace):
    report = verify(trace)
    assert report["resistance_includes_weight"] is False
    assert report["result"]["false_finish"] and not report["result"]["timeout"]
    assert report["result"]["time_s"] == 10 / FPS
    assert report["failures"] == [] and not report["events"]
    assert len(report["source_sha256"]) == 64 and report["versions"]
    w = Dig(replay=trace)
    start = w.job.bed(0.1)
    w.step(10)
    assert w.finished
    w.reset()
    np.testing.assert_array_equal(start, w.height)


def test_legacy_peak_keeps_its_original_definition(trace, tmp_path):
    from hma.world.qualify import _check_evidence

    with np.load(trace, allow_pickle=False) as archive:
        data = dict(archive)
    del data["resistance_includes_weight"]
    path = tmp_path / "legacy.npz"
    np.savez(path, **data)
    report = verify(path)
    assert not report["failures"]
    assert report["resistance_includes_weight"] is True
    assert report["monitor"] == verify(trace)["monitor"]
    with pytest.raises(ValueError, match="without carried weight"):
        _check_evidence(path, report, "interrupted", "cpu", 0.1, 256)


@pytest.mark.parametrize("claimed", [False, True])
def test_finish_at_reset_replays_initial_frame(tmp_path, claimed):
    from hma.world.experiment import _compare_trace, run

    path = tmp_path / "initial.npz"
    env = Trials(dx=0.1)
    env.reset([Scenario(19, "validation")], record=True)
    (original,) = env.finish(claimed=[claimed])
    env.save_inputs(path)
    w = Dig(replay=path)
    assert w.finished and w.stage == "Trial" and len(w.commands) == 0
    w.step()
    assert w.index == w.data.time == 0
    report = verify(path)
    assert report["failures"] == report["events"] == []
    result = report["result"]
    assert result["steps"] == result["time_s"] == 0
    assert result["claimed"] is result["false_finish"] is claimed
    assert not result["complete"] and not result["timeout"]
    assert result["missing_m3"] == result["target_m3"] > 0
    assert report["monitor"] == original
    _, jobs, actions, claims = read_inputs(path)
    rerun = run(env, jobs, actions, claimed=claims, record=True)
    assert rerun["decisions"] == 0 and _compare_trace(path, env) is None


@pytest.mark.parametrize("landing", ["single", "rounded", "spread", "moving", "spill"])
def test_accounted_landing_cannot_connect_disconnected_transfers(trace, landing):
    w = Dig(replay=trace)
    n = len(w.height)
    tip = np.array([0.05, -0.15, 0.0])
    mass = 0.3 if landing == "rounded" else 0.5
    if landing in ("moving", "spread"):
        w._packet_offsets = np.array([0, 2, 2])
        w._slots = np.array([0, 1])
        w._packets = np.array([[*tip, mass / 2]] * 2)
        speed = 3.2 if landing == "moving" else 0
        w._velocity = np.array([[0, speed, -3.2]] * 2)
    if landing == "spread":
        x, y = np.mgrid[-2:3, -2:3]
        deposit = ((100 + x) * n + 98 + y).ravel()
        weights = (3 - np.hypot(x, y)).ravel()
    elif landing == "spill":
        deposit = np.array([95, 105]) * n + 98
        weights = np.ones(2)
    else:
        deposit = np.array([100 * n + 98])
        weights = np.ones(1)
    unit = w.soil.density * w._dx**2
    before = np.float32(0.0 if landing == "single" else 0.1)
    after = (float(before) + mass * weights / weights.sum() / unit).astype(np.float32)
    cells = np.r_[deposit, 100 * n + 90, 100 * n + 106]
    net = np.r_[(after.astype(float) - before) * unit, -2.0, 2.0]
    exchange = cells, net, np.zeros_like(net)
    impacts = _impacts(w, 1)
    assert not _balanced_transfers(w, tip, exchange, impacts, 0, mass)
    cells[-1] = 100 * n + 95
    assert _balanced_transfers(w, tip, exchange, impacts, 0, mass)
    net[-2:] = 0
    assert _balanced_transfers(w, tip, exchange, impacts, 0, mass)


def test_inferred_pickup_shares_the_rounding_budget_with_nearby_changes(trace):
    w = Dig(replay=trace)
    tip = np.array([0.05, 0.05, 0.0])
    cells = 100 * len(w.height) + np.array([98, 100, 102])
    unit = w.soil.density * w._dx**2
    small = 0.75e-5 * unit
    net = np.array([-small, -1.0 - small, 2 * small])
    impacts = _impacts(w, 1)
    assert _balanced_transfers(w, tip, (cells, net, None), impacts, 1.0, 0)
    net[-1] = 0
    assert not _balanced_transfers(w, tip, (cells, net, None), impacts, 1.0, 0)


def test_balanced_push_cannot_bridge_a_larger_transfer(trace):
    w = Dig(replay=trace)
    impacts = _impacts(w, 1)
    tip = w.data.site("bucket_tip").xpos
    cells = 100 * len(w.height) + np.array([90, 98, 99, 106])
    net = np.array([0.0, -0.5, 0.5, 0.0])
    exchange = cells, net, np.zeros_like(net)
    assert _balanced_transfers(w, tip, exchange, impacts, 0, 0)
    net[[0, 3]] = [-2.0, 2.0]
    assert not _balanced_transfers(w, tip, exchange, impacts, 0, 0)
    cells[-1] = cells[0] + 5
    assert _balanced_transfers(w, tip, exchange, impacts, 0, 0)


def test_grams_settling_through_a_balanced_patch_are_not_a_transfer(trace):
    w = Dig(replay=trace)
    impacts = _impacts(w, 1)
    tip = w.data.site("bucket_tip").xpos
    row = np.array([92, 98, 99, 104])
    for rows, settled, balanced in (
        ([100], 0.0003, True),
        ([100], 0.002, False),
        ([100, 112], 0.0009, False),
    ):
        cells = np.concatenate([i * len(w.height) + row for i in rows])
        net = np.tile([-settled, -0.05, 0.05, settled], len(rows))
        exchange = cells, net, np.zeros_like(net)
        assert _balanced_transfers(w, tip, exchange, impacts, 0, 0) == balanced


@pytest.mark.parametrize(
    "source, extra_kg, error",
    [
        (115, 0, None),
        (84, 0, "Unbalanced local soil transfer at frame 10"),
        (115, 1, "Recorded result disagrees with delivered_kg"),
    ],
)
def test_finish_requires_local_transfer_even_within_machine_reach(
    trace, monkeypatch, source, extra_kg, error
):
    from hma.world.scoring import score
    from hma.world.verify import _events, _terrain_events

    w = Dig(replay=trace)
    bed = w.job.bed(w._dx)
    target = bed.copy()
    target[100, source] -= 0.125
    monkeypatch.setattr(Scenario, "_grade", lambda self, dx: target)
    cells = np.array([source, 120]) + 100 * len(bed)
    at = w._offsets[-2]
    insert = at + np.searchsorted(w._cells[at:], cells)
    w._cells = np.insert(w._cells, insert, cells)
    w._values = np.insert(w._values, insert, [[-0.125, 0], [0.125, 0]], axis=0)
    w._parts = np.insert(w._parts, insert, [[-0.125], [0.125]], axis=0)
    w._offsets[-1] += 2
    w._validate()
    w.step(len(w.commands))
    result = score(
        bed,
        target,
        *w.job.masks(w._dx),
        w.height,
        w.compaction,
        w.inventory,
        w.airborne,
        dx=w._dx,
        density=w.soil.density,
    )
    assert result["complete"] and result["delivered_kg"] > result["cut_kg"] == 0
    w.summary.update(result, false_finish=False)
    w.summary["delivered_kg"] += extra_kg
    w.reset()
    errors = []
    _terrain_events(w, errors)
    assert errors == ([error] if source == 84 else [])
    replay = _events(w, errors)["result"]
    assert errors == ([error] if error else [])
    assert replay["complete"] is (error is None)
    assert replay["false_finish"] is (error is not None)


@pytest.mark.parametrize(
    "channel",
    ["issued", "retargeted", "signals", "summary", "missing", "no-source", "no-summary", "scalar"],
)
def test_damaged_trace(trace, tmp_path, channel):
    with np.load(trace, allow_pickle=False) as archive:
        data = dict(archive)
    if channel == "issued":
        data["issued"][0, 0, 0] += 0.001
    elif channel == "retargeted":
        data["actions"][:, 0, 4:] = 1.25
        data["issued"][:, 0, 4:] = 1.25
    elif channel == "signals":
        data["signals"][7, 0, 0] += 0.1
    elif channel == "no-source":
        del data["source_sha256"]
    elif channel == "missing":
        del data["w0_frames"]
    elif channel == "no-summary":
        del data["w0_summary"]
    elif channel == "scalar":
        data["w0_summary"] = 0
    else:
        d = json.loads(data["w0_summary"].item())
        d["complete"] = True
        data["w0_summary"] = json.dumps(d)
    path = tmp_path / "damaged.npz"
    np.savez(path, **data)
    if channel == "no-source":
        with pytest.raises(ValueError, match="Missing recording provenance"):
            verify(path)
    elif channel == "scalar":
        with pytest.raises(ValueError, match="Invalid recorded summary"):
            verify(path)
    elif channel in ("issued", "retargeted", "missing", "no-summary"):
        with pytest.raises(ValueError, match="Issued|Invalid trial inputs|Missing state"):
            verify(path)
    else:
        message = (
            "Instrument mismatch at frame 7"
            if channel == "signals"
            else "Recorded result disagrees with complete"
        )
        report = verify(path)
        assert message in report["failures"]
        if channel == "signals":
            assert report["inspect_wall"]
        else:
            assert report["monitor"]["recorded_complete"]
            assert not report["result"]["complete"]


@pytest.mark.parametrize("legacy", [True, False])
def test_ballistic_collapse_cannot_hide_behind_mass(legacy):
    from types import SimpleNamespace

    t = np.arange(3)[:, None] / 32
    p = np.zeros((3, 3, 4))
    p[:, :, 1] = [-0.28, 0, 0.28]
    p[:, :, 2] = 2 - 4.905 * t**2
    p[:, :, 3] = 1
    v = np.zeros((3, 3, 3))
    v[:, :, 2] = -9.81 * t
    w = SimpleNamespace(
        _slots=None if legacy else np.tile(np.arange(3), 3),
        _packets=p.reshape(-1, 4),
        _velocity=v.reshape(-1, 3),
        _packet_offsets=np.arange(0, 10, 3),
        _frames=np.zeros((3, 12)),
    )
    errors = []
    assert _flight(w, errors)["packet_intervals"] > 0
    assert errors == []
    p[1, :, 1] = 0
    _flight(w, errors)
    assert errors == ["Ballistic discontinuity at frame 1"]


def test_candidate_has_fine_grid_and_both_drivers():
    cases = _cases("candidate")
    assert ("reference", 0.025, 1024) in cases
    assert {dx for kind, dx, hz in cases if kind == "interrupted"} == {0.025, 0.05}
    assert len(_cases("campaign")) == 6


@pytest.mark.cuda
def test_lane_trace_isolation(tmp_path):
    jobs = [Scenario(2), Scenario(83)]
    env = Trials(2, dx=0.1, device="cuda:0", horizon=240)
    env.reset(jobs)
    env.step([j.commands()[0] for j in jobs])
    env.reset(jobs, record=True)
    for a in np.stack([j.commands()[:240] for j in jobs], axis=1):
        env.step(a)
    results = env.finish(claimed=[False, True])
    path = tmp_path / "batch.npz"
    env.save_inputs(path)
    assert read_inputs(path)[1] == jobs
    with np.load(path) as data:
        totals = [data[f"w{i}_cut_kg"].sum() for i in range(2)]
    assert min(totals) > 0 and totals[0] != totals[1]
    for i, r in enumerate(results):
        report = verify(path, lane=i)
        assert not report["failures"]
        assert report["result"]["false_finish"] == bool(i)
        assert report["result"]["target_m3"] == r["target_m3"]


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize(
    "error, status, channel",
    [(RuntimeError, "failed", "failures"), (ValueError, "incomplete", "missing")],
)
def test_resume_preserves_failed_attempt(tmp_path, monkeypatch, partial, error, status, channel):
    from hma.world import qualify

    calls = []

    def measure(path, *args):
        calls.append(path)
        if partial:
            with path.open("xb") as f:
                np.savez(f, actions=[1])
        raise error("Trial at decision 1 - injected failure")

    monkeypatch.setattr(qualify, "_cases", lambda profile: [("interrupted", 0.1, 256)])
    monkeypatch.setattr(qualify, "_measure", measure)
    args = (tmp_path, "smoke", "cpu", 83)
    first = qualify.qualify(*args)
    assert first["status"] == status and not first["cases"]
    assert "Trial at decision 1 - injected failure" in first[channel][0]
    evidence = {p: p.read_bytes() for p in tmp_path.iterdir()}
    assert calls[0].exists() == partial and not calls[0].with_suffix(".json").exists()
    assert qualify.qualify(*args) == first
    assert "different run" in qualify.qualify(*args[:3], 84)["missing"][0]
    assert len(calls) == 1
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == evidence


@pytest.mark.parametrize("partial", [False, True])
def test_resume_after_interruption(tmp_path, monkeypatch, partial):
    from hma.world import qualify

    def measure(path, *args):
        if partial:
            path.write_bytes(b"partial")
        snapshot = tmp_path / "abrupt"
        snapshot.mkdir()
        for item in path.parent.iterdir():
            (snapshot / item.name).write_bytes(item.read_bytes())
        raise KeyboardInterrupt("cancelled")

    monkeypatch.setattr(qualify, "_cases", lambda profile: [("reference", 0.1, 256)])
    monkeypatch.setattr(qualify, "_measure", measure)
    with pytest.raises(KeyboardInterrupt):
        qualify.qualify(tmp_path / "cancelled", "smoke", "cpu", 83)
    monkeypatch.setattr(qualify, "_measure", lambda *args: pytest.fail("retried interrupted case"))
    for folder, reason in [("cancelled", "KeyboardInterrupt cancelled"), ("abrupt", "no cause")]:
        resumed = qualify.qualify(tmp_path / folder, "smoke", "cpu", 83)
        assert resumed["status"] == "incomplete" and not resumed["cases"]
        assert reason in resumed["missing"][0] and not resumed["failures"]


def test_resume_requires_unchanged_source_settings_result_and_evidence(trace, tmp_path):
    from hma.world.qualify import _asset_hash, _checkpoint, _receipt_hash
    from hma.world.recording import provenance

    identity = dict(**provenance("cpu"), assets_sha256=_asset_hash(), seed=83, profile="smoke")
    path = tmp_path / "interrupted-256-100.npz"
    path.write_bytes(trace.read_bytes())
    args = (tmp_path, path.stem, identity, "interrupted", 0.1, 256)
    with pytest.raises(ValueError, match="Unfinished evidence"):
        _checkpoint(*args)
    result = verify(path)
    saved = dict(identity=identity, result=result, result_sha256=_receipt_hash(result))
    receipt = path.with_suffix(".json")
    receipt.write_text(json.dumps(saved))
    assert _checkpoint(*args)["sha256"] == result["sha256"]
    with pytest.raises(ValueError, match="different run"):
        _checkpoint(tmp_path, path.stem, dict(identity, seed=84), *args[3:])
    result["failures"].append("changed")
    receipt.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="result changed"):
        _checkpoint(*args)
    result["failures"].clear()
    receipt.write_text(json.dumps(saved))
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="evidence changed"):
        _checkpoint(*args)


def test_qualification_rejects_shifted_arm(trace, tmp_path, monkeypatch):
    from hma.world import qualify

    read = Path.read_bytes

    def shifted_arm(path):
        data = read(path)
        if path.name != "arm.obj":
            return data
        lines = data.splitlines(keepends=True)
        for i, line in enumerate(lines):
            if line.startswith(b"v "):
                x, y, z = map(float, line.split()[1:])
                lines[i] = f"v {x + 0.001} {y} {z}\n".encode()
        return b"".join(lines)

    def measure(path, *args):
        path.write_bytes(trace.read_bytes())
        return verify(path)

    monkeypatch.setattr(qualify, "_cases", lambda profile: [("interrupted", 0.1, 256)])
    monkeypatch.setattr(qualify, "_measure", measure)
    args = (tmp_path, "smoke", "cpu", 83)
    original = qualify.qualify(*args)
    assert original["status"] == "passed"
    assert qualify.qualify(*args) == original
    monkeypatch.setattr(Path, "read_bytes", shifted_arm)
    with pytest.raises(ValueError, match="Invalid excavation recording"):
        verify(trace)
    changed = qualify.qualify(*args)
    assert changed["source_sha256"] == original["source_sha256"]
    assert changed["assets_sha256"] != original["assets_sha256"]
    assert changed["status"] == "incomplete" and not changed["cases"]
    monkeypatch.setattr(qualify, "_asset_hash", lambda: original["assets_sha256"])
    assert "different machine model" in qualify.qualify(*args)["missing"][0]


@pytest.mark.parametrize("mismatch", [False, True])
def test_campaign_checks_every_machine(trace, tmp_path, monkeypatch, mismatch):
    from hma.world import qualify

    with np.load(trace) as archive:
        inputs = {
            k: archive[k] for k in archive.files if not k.startswith("w0_") and k != "signals"
        }
    inputs = signed(inputs, trace=False)
    other = signed(inputs, expected_model="0" * 64)

    def measure(path, *args):
        files = {}
        for i in range(6):
            batch = path.with_name(f"{path.stem}-{i}.npz")
            np.savez(batch, **(other if mismatch and i == 5 else inputs))
            files[batch.name] = qualify._digest(batch)
        return dict(inputs=files, results=[{}] * 6, failures=[], inspect_wall=False)

    monkeypatch.setattr(qualify, "_cases", lambda profile: [("sand", 0.1, 256)])
    monkeypatch.setattr(qualify, "_measure", measure)
    report = qualify.qualify(tmp_path, "campaign", "cpu", 83)
    if mismatch:
        assert report["status"] == "incomplete"
        assert "5.npz uses a different machine" in report["missing"][0]
        assert not list(tmp_path.glob("*.json"))
        assert qualify.qualify(tmp_path, "campaign", "cpu", 83) == report
    else:
        assert report["status"] == "passed"
        assert qualify.qualify(tmp_path, "campaign", "cpu", 83) == report
        monkeypatch.setattr(qualify, "_signature", lambda model: "0" * 64)
        assert qualify.qualify(tmp_path, "campaign", "cpu", 83)["status"] == "incomplete"
    assert len(list(tmp_path.glob("*.npz"))) == 6


@pytest.mark.parametrize(
    ("field", "value", "expected"),
    [
        ("steps", 2, "Substep count"),
        ("time_s", 11111, "Recorded result disagrees with time_s"),
        ("time_s", 10 / FPS + 1e-8, "Recorded result disagrees with time_s"),
        ("longest_unsupported_s", 0.125, "Operating limit"),
        ("residual_j", 1000, "Hydraulic energy"),
    ],
)
def test_corrupt_summary(trace, tmp_path, field, value, expected):
    with np.load(trace, allow_pickle=False) as archive:
        data = dict(archive)
    measurements = json.loads(data["w0_summary"].item())
    measurements[field] = value
    data["w0_summary"] = json.dumps(measurements)
    path = tmp_path / "damaged.npz"
    np.savez(path, **data)
    report = verify(path)
    assert any(reason.startswith(expected) for reason in report["failures"])
    assert report["result"]["time_s"] == 10 / FPS


@pytest.mark.parametrize(
    "field, value",
    [
        ("time_s", None),
        ("time_s", float("nan")),
        ("time_s", [10 / FPS]),
        ("time_s", False),
        ("complete", 0),
        ("false_finish", 1),
        ("delivered_kg", None),
        ("cut_kg", False),
        ("steps", 80.0),
        ("runner_tick", -1),
        ("steel_tick", 11),
        ("max_step_residual_fraction", None),
    ],
)
def test_missing_or_malformed_summary_field(trace, tmp_path, field, value):
    with np.load(trace, allow_pickle=False) as archive:
        data = dict(archive)
    summary = json.loads(data["w0_summary"].item())
    if value is None:
        del summary[field]
    else:
        summary[field] = value
    data["w0_summary"] = json.dumps(summary)
    path = tmp_path / "damaged.npz"
    np.savez(path, **data)
    with pytest.raises(ValueError, match="Invalid recorded"):
        verify(path)


def test_average_velocity_covers_the_steps_since_the_last_reading_or_reset(monkeypatch):
    world = Dig(device="cpu", dx=0.1)
    speeds, step = [], mj.mj_step2
    monkeypatch.setattr(mj, "mj_step2", lambda m, d: (step(m, d), speeds.append(d.qvel.copy())))
    world.step()
    assert world._velocity_sum is None
    world.record_steps(True)
    for _ in range(2):
        speeds.clear()
        world.step()
        np.testing.assert_allclose(world.take_velocity(8)[0], np.mean(speeds, axis=0), atol=1e-15)
    assert speeds[-1].any() and not world.take_velocity(8).any()
    world.step()
    world.reset()
    assert not world.take_velocity(8).any()


@pytest.mark.cuda
def test_cuda_average_velocity_restarts_with_its_site_and_moves_nothing():
    job = Scenario(83)
    commands = np.repeat(job.commands()[:40, None], 2, axis=1)
    plain, recorded = (Trials(2, dx=0.1, device="cuda:0") for _ in range(2))
    plain.reset([job, job])
    recorded.reset([job, job], record=True)
    for a in commands:
        plain.step(a)
        recorded.step(a)
    for a, b in zip(plain._engine.snapshot(), recorded._engine.snapshot(), strict=True):
        np.testing.assert_array_equal(a, b)
    assert plain._engine._velocity_sum is None
    recorded._engine.run(np.repeat(commands[-1:], 8, axis=0))
    recorded._engine.reset(np.array([True, False]))
    first, second = recorded._engine.take_velocity(8)
    assert not first.any() and second.any()
    recorded.close()
    assert recorded._engine._velocity_sum is None


def test_recordings_without_the_average_velocity_keep_the_frame_end_rule(trace, tmp_path):
    with np.load(trace) as archive:
        data = dict(archive)
    path = tmp_path / "recording.npz"
    slow = data["mean_velocity"].copy()
    slow[5:, 0, 0] += 1e-4
    np.savez(path, **dict(data, mean_velocity=slow))
    assert verify(path)["failures"] == ["Pose disagrees with velocity at frame 5"]
    for damaged in (slow[:-1], slow[:, :, :-1], slow * np.nan):
        np.savez(path, **dict(data, mean_velocity=damaged))
        with pytest.raises(ValueError, match="mean velocities"):
            verify(path)
    del data["mean_velocity"]
    np.savez(path, **data)
    assert verify(path)["failures"] == []


def test_same_device_rerun_checks_states_against_accepted_commands(trace, tmp_path):
    from hma.world.experiment import _compare_trace, run

    config, jobs, actions, claims = read_inputs(trace)
    env = Trials(**config)
    try:
        run(env, jobs, actions, claimed=claims, record=True)
        assert _compare_trace(trace, env) is None
        with np.load(trace) as archive:
            damaged = dict(archive)
        legacy = {key: value for key, value in damaged.items() if not key.startswith("w0_cut_")}
        path = tmp_path / "legacy.npz"
        np.savez(path, **legacy)
        assert _compare_trace(path, env) is None
        np.savez(path, **legacy, w0_cut_offsets=damaged["w0_cut_offsets"])
        assert _compare_trace(path, env) == "w0_cut_cells"
        path = tmp_path / "drifting.npz"
        np.savez(path, **dict(damaged, mean_velocity=damaged["mean_velocity"] + 1e-9))
        assert _compare_trace(path, env) == "mean_velocity"
        damaged["w0_frames"][3, 0] += 0.01
        path = tmp_path / "moved.npz"
        np.savez(path, **damaged)
        assert _compare_trace(path, env) == "w0_frames"
        actions[2, 0, 4] = 0.5
        run(env, jobs, actions, claimed=claims, record=True)
        assert _compare_trace(trace, env) == "signals"
    finally:
        env.close()


def test_contact_missed_by_the_recorded_summary(trace):
    from hma.world.verify import _events

    world = Dig(replay=trace)
    original = world.height.copy()
    world.step(5)
    geom = world.data.geom("bucket_runner_1")
    mesh = world.model.mesh(world.model.geom("bucket_runner_1").dataid[0])
    vertex = world.model.mesh_vert[mesh.vertadr[0]] @ geom.xmat.reshape(3, 3).T + geom.xpos
    i, j = np.floor((vertex[:2] + 10) / world._dx).astype(int)
    cell = i * len(original) + j
    ids = cell + np.arange(5)
    ground = original.ravel()[ids]
    rise = vertex[2] + 0.18 - ground[0]
    for frame in (5, 6):
        a, b = world._offsets[frame : frame + 2]
        at = a + np.searchsorted(world._cells[a:b], ids)
        h = ground + rise * np.array([1, -0.25, -0.25, -0.25, -0.25]) if frame == 5 else ground
        world._cells = np.insert(world._cells, at, ids)
        world._values = np.insert(world._values, at, np.column_stack([h, np.zeros(5)]), axis=0)
        world._parts = np.insert(world._parts, at, h[:, None], axis=0)
        world._offsets[frame + 1 :] += 5
    world._validate()
    world.reset()
    errors = []
    assert _events(world, errors)["inspect_wall"]
    assert "Unreported contact in replay" in errors


def test_recorded_range_matches_sequential_steps(trace, monkeypatch, capsys):
    import sys

    import glfw

    from hma.world.__main__ import main
    from hma.world.playback import Playback
    from hma.world.viewer import _Dig

    sequential = Dig(replay=trace)
    saved = Playback(trace, tick=4, until=8)
    view = _Dig(saved)
    for _ in range(4):
        sequential.step()
    expected = saved.sample()
    assert expected["tick"] == 4 and expected["time_s"] == 4 / FPS
    view.command(glfw.KEY_SPACE)
    view.advance(0)
    view.advance(0.1)
    view.advance(0.2)
    assert not view.playing and saved.index == 8
    for _ in range(4):
        view.command(glfw.KEY_LEFT)
    assert saved.sample() == expected
    for name in ("height", "compaction", "particles", "inventory", "oil", "loads", "wrench"):
        np.testing.assert_array_equal(getattr(saved, name), getattr(sequential, name))
    np.testing.assert_array_equal(saved.data.qpos, sequential.data.qpos)
    np.testing.assert_array_equal(saved.model.hfield_data, sequential.model.hfield_data)
    view.command(glfw.KEY_RIGHT)
    assert saved.index == 5
    view.command(glfw.KEY_R)
    assert saved.sample() == expected
    with pytest.raises(ValueError, match="tick"):
        Playback(trace, tick=11)
    with pytest.raises(ValueError, match="lane"):
        Playback(trace, lane=1)
    args = ["hma.world", "--scene", "dig", "--replay", str(trace), "--json", "--tick", "4"]
    monkeypatch.setattr(sys, "argv", [*args, "--until", "6"])
    capsys.readouterr()
    main()
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert rows[0] == expected
    assert [row["tick"] for row in rows] == [4, 5, 6]
