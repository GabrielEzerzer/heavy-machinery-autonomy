"""State evidence for arbitrary drivers and independent checks of individual damaged channels."""

import json
import os

import numpy as np
import pytest

from hma.world.dig import Dig
from hma.world.scenario import Scenario
from hma.world.verify import _flight, verify

pytest.importorskip("warp")

from hma.world.qualify import _cases
from hma.world.trials import Trials, read_inputs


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


def test_unscheduled_driver_preserves_false_finish(trace):
    report = verify(trace)
    assert report["result"]["false_finish"] and not report["result"]["timeout"]
    assert report["failures"] == [] and not report["events"]
    assert len(report["source_sha256"]) == 64 and report["versions"]
    w = Dig(replay=trace)
    start = w.job.bed(0.1)
    w.step(10)
    assert w.finished
    w.reset()
    np.testing.assert_array_equal(start, w.height)


@pytest.mark.parametrize("channel", ["issued", "signals", "summary", "missing"])
def test_damaged_trace(trace, tmp_path, channel):
    with np.load(trace, allow_pickle=False) as archive:
        data = dict(archive)
    if channel == "issued":
        data["issued"][0, 0, 0] += 0.001
    elif channel == "signals":
        data["signals"][7, 0, 0] += 0.1
    elif channel == "missing":
        del data["w0_frames"]
    else:
        d = json.loads(data["w0_summary"].item())
        d["complete"] = True
        data["w0_summary"] = json.dumps(d)
    path = tmp_path / "damaged.npz"
    np.savez(path, **data)
    if channel in ("issued", "missing"):
        with pytest.raises(ValueError, match="Issued|Missing state"):
            verify(path)
    else:
        message = (
            "Instrument mismatch at frame 7"
            if channel == "signals"
            else "Recorded result disagrees with complete"
        )
        assert message in verify(path)["failures"]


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


@pytest.mark.skipif(os.getenv("HMA_TEST_CUDA") != "1", reason="requires CUDA")
def test_lane_trace_isolation(tmp_path):
    jobs = [Scenario(2), Scenario(83)]
    env = Trials(2, dx=0.1, device="cuda:0", horizon=4)
    env.reset(jobs, record=True)
    for a in np.stack([j.commands()[:4] for j in jobs], axis=1):
        env.step(a)
    results = env.finish(claimed=[False, True])
    path = tmp_path / "batch.npz"
    env.save_inputs(path)
    assert read_inputs(path)[1] == jobs
    for i, r in enumerate(results):
        report = verify(path, lane=i)
        assert not report["failures"]
        assert report["result"]["false_finish"] == bool(i)
        assert report["result"]["target_m3"] == r["target_m3"]
