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
    data["frames"][FPS, -8:-6] = 0
    np.savez(path, **data)
    assert any("Settled loads" in error for error in verify(path)["failures"])
