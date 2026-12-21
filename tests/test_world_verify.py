"""Replay a real CPU excavation in CI and challenge the physical checks with a valid archive."""

import numpy as np
import pytest

from hma.world.dig import FPS, Dig
from hma.world.verify import verify


def test_two_pass_recording_and_missing_support(tmp_path):
    path = tmp_path / "coarse.npz"
    live = Dig(device="cpu", dx=0.1)
    live.record(path)
    result = verify(path)
    assert not result["failures"]
    assert result["final"] == live.earthwork()
    assert result["final"]["delivered_kg"] > 200
    for event in result["passes"]:
        assert event["carry_kg"] > 50
        assert event["delivery_kg"] == pytest.approx(event["carry_kg"], abs=0.1)
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    frames = data["frames"]
    frames[FPS, -8:-6] = 0
    swing = live._stages.index("Swing 1")
    frames[swing + 5 : swing + 30, -8:-6] = 0
    frames[swing : live._stages.index("Retract 1"), 7] = frames[swing, 7]
    drive = live._stages.index("Drive")
    nq = live.model.nq
    frames[drive:-1, :nq] = frames[drive, :nq]
    frames[drive:-1, nq : nq + 3] = 0
    packets = data["particles"]
    receiving = packets[:, 1] > 2
    packets[receiving, 2] -= 5
    packets[receiving, 3] *= 0.1
    frames[:, -11] += 0.9 * frames[:, -9]
    frames[:, -9] *= 0.1
    data["values"][data["cells"] % 200 >= 120, 0] *= 0.1
    np.savez(path, **data)
    errors = verify(path)["failures"]
    for reason in ("Settled loads", "support", "swing", "underground", "empty", "velocity"):
        assert any(reason in error for error in errors), reason
