"""Cheap controller checks use synthetic sensor values and no physics or rendering."""

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("gymnasium")

from hma.extraction.control import HIGH, LOW, Controller
from hma.local_cycle.controls import CASES, CONTROLS, demonstration
from hma.local_cycle.driver import (
    CALIBRATION,
    DECISIONS,
    RATE,
    SIZE,
    calibration,
    carry,
    grids,
    history,
    surfaces,
    targets,
    task,
)
from hma.local_cycle.environment import Cycle
from hma.world.memory import CURRENT, DISTURBED
from hma.world.scenario import Scenario

pytestmark = pytest.mark.train_extra


def test_swing_bounded_without_track_commands():
    q = np.r_[0, LOW, 0, 0]
    assert np.allclose(targets(q, np.ones(4))[:4] - q[:4], RATE)
    assert np.array_equal(targets(np.r_[np.pi, HIGH, 1, 1], np.ones(4)), np.r_[np.pi, HIGH, 0, 0])
    assert np.array_equal(targets(q, -np.ones(4))[1:], q[1:])
    for action in (np.ones(3), np.ones(5), np.full(4, np.nan), np.full(4, 1.01)):
        with pytest.raises(ValueError):
            targets(q, action)


@pytest.mark.parametrize("case", CASES)
def test_development_controls_share_setup_and_action_space(case):
    spec = Scenario(case["site"]).specification()
    patch, zone = task(spec, case["practice"])
    assert zone.y - zone.radius > spec["receive_above_y_m"]
    rows = np.array(list(calibration(spec["swing_deg"])))
    assert rows.shape == (CALIBRATION, 6) and not rows[:, 4:].any()
    assert np.allclose(rows[-1, :4], carry(spec["swing_deg"]))
    for name in CONTROLS:
        q = demonstration(patch, name)
        assert q.shape == (DECISIONS, 4)
        assert np.isfinite(q).all() and (abs(q[:, 0]) <= np.pi).all()
        assert (q[:, 1:] >= LOW).all() and (q[:, 1:] <= HIGH).all()
    assert Cycle.observation_space.shape == (SIZE,)
    assert Cycle.action_space.shape == (4,)


def test_same_observed_height_different_target_and_unobserved_ground():
    patch, zone = task(Scenario(19).specification(), "normal")
    idx = grids(patch, zone)
    before = {k: np.full((400, 400), x) for k, x in (
        ("height", 0.03), ("sigma", 0.02), ("seen_s", 4.0), ("state", CURRENT),
    )}
    view = {k: v.copy() for k, v in before.items()}

    def obs():
        return surfaces(idx, before, view, patch.depth_m, 4.1).reshape(2, -1, 9)

    initial = obs()
    changed = surfaces(idx, before, view, 0.1, 4.1).reshape(initial.shape)
    assert not np.array_equal(initial[0], changed[0])
    assert np.array_equal(initial[1], changed[1])
    assert not np.array_equal(idx[0], grids(replace(patch, far_m=6), zone)[0])
    view["height"] += 0.03
    assert np.allclose(obs()[:, :, 0] - initial[:, :, 0], 0.12)
    assert np.array_equal(obs()[:, :, 6], initial[:, :, 6])
    view["state"][:] = DISTURBED
    assert not obs()[:, :, 4].any() and obs()[:, :, 5].all()
    view["seen_s"][:] = np.nan
    assert not obs()[:, :, :5].any()
    assert np.isfinite(obs()).all()


@pytest.mark.parametrize("width", [1, 2, 16, 32])
def test_local_features_and_policy_are_independent_across_batch_rows(width):
    torch = pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from hma.local_cycle.pilot import policy

    torch.set_num_threads(1)
    model = policy(Cycle.__new__(Cycle), 17)
    batch = []
    for i in range(width):
        control = Controller()
        for j in range(1 + i % 32):
            t = (100 * i + j) / 32
            control.history.append((np.r_[np.full(34, i / 32), t, t + 1 / 32, 1], 1))
        obs = np.zeros(SIZE, np.float32)
        h = history(control, 1)
        assert h[34] == -1 / 32 and h[35] == 0
        obs[23 : 23 + len(h)] = h / 8
        batch.append(obs)
    batch = torch.tensor(np.stack(batch))

    def predict(rows):
        with torch.no_grad():
            actions, values, _ = model.policy(rows, deterministic=True)
            return torch.cat((actions, values), dim=1)

    expected = torch.cat([predict(row[None]) for row in batch])
    torch.testing.assert_close(predict(batch), expected, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(predict(batch.flip(0)), expected.flip(0), atol=1e-6, rtol=1e-5)
    batch[1:] += 1
    torch.testing.assert_close(predict(batch)[0], expected[0], atol=1e-6, rtol=1e-5)
