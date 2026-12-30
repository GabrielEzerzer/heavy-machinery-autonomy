"""Joining a step's launches changes no bit of what a digging and driving machine does."""

from contextlib import nullcontext

import numpy as np
import pytest

from hma.world.scenario import Scenario

pytestmark = pytest.mark.cuda

DUG = np.radians([0, 5, 95, 40])


def _worlds():
    from hma.world.worlds import Worlds

    worlds = Worlds(2, device="cuda:0", horizon=64, dx=0.1, hz=256, material="sand")
    worlds.reset({i: Scenario(seed=i, material="sand") for i in range(2)})
    return worlds._batch


def _state(batch):
    t, d = batch.terrain, batch.d
    arrays = [d.qpos, d.qvel, d.qacc, d.ctrl, d.qfrc_applied, d.efc.force, d.solver_niter]
    arrays += [t.height, t.compaction, t.wrench, t.tool.inventory, t.shell.stored, t.tracks.history]
    return [a.numpy() for a in (*arrays, batch.oil)]


def test_joined_launches_change_no_bit(monkeypatch):
    joined, separate = _worlds(), _worlds()
    monkeypatch.setattr(separate, "_joined", nullcontext, raising=False)
    ready = joined.model.key_qpos[0, 7:11]
    for tick in range(40):
        commands = np.zeros((16, 2, 6))
        commands[:, 0, :4] = ready + min(1, tick / 25) * (DUG - ready)
        commands[:, 1, :4] = ready
        commands[:, 1, 4:] = 0.4, 0.28
        for batch in (joined, separate):
            batch.advance(commands)
        for a, b in zip(_state(joined), _state(separate), strict=True):
            np.testing.assert_array_equal(a, b)
    assert joined.terrain.tool.inventory.numpy()[0, 0] > 0
