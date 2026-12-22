"""Gross column cuts remain visible when other soil replaces them in the same frame."""

import json

import numpy as np
import pytest

from hma.world.dig import Dig
from hma.world.recording import Trace
from hma.world.scenario import Scenario

pytest.importorskip("warp")

from hma.world.trials import Trials, _binding
from test_world_cutting import Bed


def test_committed_cut_includes_compaction_and_resets_only_selected_worlds():
    bed = Bed("cpu", count=2, dx=0.1, dt=1 / 256)
    bed.c.numpy().fill(0.1)
    bed.tool.record_cuts(True)
    for i in range(17):
        bed.step(-i / 256, -0.1, velocity=(-1, 0, 0))
    expected = (np.float64(np.float32(0.1)) - bed.c.numpy().astype(float) - bed.h.numpy()) * (
        bed.density * bed.dx**2
    )
    cut = bed.tool.cut_kg.numpy()
    assert cut[0].sum() > 0
    np.testing.assert_allclose(cut, expected, atol=1e-12)
    np.testing.assert_allclose(cut.sum(axis=(1, 2)), bed.tool.inventory.numpy()[:, 0], atol=1e-12)
    bed.tool.reset(np.array([True, False]))
    assert not cut[0].any()
    np.testing.assert_allclose(cut[1], expected[1], atol=1e-12)


def test_refilled_columns_are_recorded_independently_of_net_change():
    h = np.zeros((2, 2), np.float32)
    c = np.zeros_like(h)
    cut = np.zeros(h.shape)
    trace = Trace(h)
    empty = np.empty(0)
    air, vel = np.empty((0, 4)), np.empty((0, 3))
    for kg in (0.0, 1.5):
        cut[0, 1] = kg
        cut[1, 0] = kg
        h[0, 1] = -kg / 3 / 16
        trace.append(empty, empty, empty, empty, empty, empty, empty, h, c, air, vel, cut)
        cut.fill(0)
    data = trace.arrays({})
    np.testing.assert_array_equal(data["cells"], [1])
    np.testing.assert_array_equal(data["cut_offsets"], [0, 0, 2])
    np.testing.assert_array_equal(data["cut_cells"], [1, 2])
    np.testing.assert_array_equal(data["cut_kg"], [1.5, 1.5])


@pytest.fixture(scope="module")
def trial(tmp_path_factory):
    env = Trials(dx=0.1)
    job = Scenario(5)
    path = tmp_path_factory.mktemp("pickup")
    for name, record in (("plain", False), ("recorded", True), ("again", False)):
        env.reset([job], record=record)
        tool = env._terrain.tool
        assert (tool.cut_kg is not None) == record
        env.step(job.commands()[:1])
        env.finish()
        assert tool.cut_kg is None
        env.save_inputs(path / f"{name}.npz")
    return path


def test_cut_evidence_only_in_full_traces_and_legacy_still_loads(trial, tmp_path):
    for name in ("plain", "again"):
        with np.load(trial / f"{name}.npz") as a:
            assert not any(key.startswith("w0_cut_") for key in a.files)
    path = trial / "recorded.npz"
    w = Dig(replay=path)
    np.testing.assert_array_equal(w._cut_offsets, [0, 0, 0])
    assert w._cut_cells.size == w._cut_kg.size == 0
    with np.load(path) as a:
        legacy = {key: a[key] for key in a.files if not key.startswith("w0_cut_")}
    config = json.loads(legacy["config"].item())
    config["schema"] = 2
    del config["trace"], config["original_attempt"], config["scoring"], config["input_sha256"]
    config["input_sha256"] = _binding(config, legacy["actions"], legacy["claims"])
    legacy["config"] = json.dumps(config)
    np.savez(tmp_path / "legacy.npz", **legacy)
    assert Dig(replay=tmp_path / "legacy.npz")._cut_offsets is None


def test_invalid_cut_evidence_is_rejected_on_read(trial, tmp_path):
    with np.load(trial / "recorded.npz") as a:
        data = dict(a)
    data["w0_frames"][1, [-12, -10]] = 3.0
    data["w0_cut_offsets"] = np.array([0, 0, 2], np.int64)
    data["w0_cut_cells"] = np.array([1, 2], np.int32)
    data["w0_cut_kg"] = np.array([1.5, 1.5])
    path = tmp_path / "cuts.npz"
    np.savez(path, **data)
    np.testing.assert_array_equal(Dig(replay=path)._cut_kg, [1.5, 1.5])
    for key, invalid in (
        ("offsets", None),
        ("offsets", [0, 1, 2]),
        ("offsets", [0, 0, 1]),
        ("cells", np.array([1, 1], np.int32)),
        ("cells", np.array([-1, 2], np.int32)),
        ("cells", np.array([1, 40000], np.int32)),
        ("cells", np.array([1, 2], np.int64)),
        ("kg", [np.nan, 1.5]),
        ("kg", [0.0, 3.0]),
        ("kg", [1.5, 1.4]),
    ):
        damaged = data.copy()
        if invalid is None:
            del damaged[f"w0_cut_{key}"]
        else:
            damaged[f"w0_cut_{key}"] = invalid
        np.savez(path, **damaged)
        with pytest.raises(ValueError, match="cut"):
            Dig(replay=path)
