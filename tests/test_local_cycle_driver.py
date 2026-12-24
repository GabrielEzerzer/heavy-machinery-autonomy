"""Cheap controller checks use synthetic sensor values and no physics or rendering."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("gymnasium")

from hma.extraction.control import HIGH, LOW, Controller
from hma.extraction.skill import Attempt
from hma.local_cycle.controls import CASES, CONTROLS, demonstration
from hma.local_cycle.driver import (
    CALIBRATION,
    DECISIONS,
    RATE,
    SIZE,
    Driver,
    MarginReference,
    calibration,
    carry,
    grids,
    history,
    surfaces,
    targets,
    task,
)
from hma.local_cycle.environment import Cycle
from hma.machine.kinematics import forward_kinematics
from hma.world.dig import FPS
from hma.world.memory import CELL, CURRENT, DISTURBED, HALF, UNKNOWN
from hma.world.scenario import Scenario

pytestmark = pytest.mark.train_extra


def test_border_floor_is_independent_of_registration_order():
    shape = (16, 16)
    cell = (8, 8)
    prior = {k: np.full(shape, x) for k, x in (
        ("height", 0.02), ("sigma", 0.025), ("seen_s", 13.75), ("state", CURRENT),
    )}
    prior["seen_s"][cell] = 12.25
    border = np.zeros(shape, bool)
    border[cell] = True

    def acquired(offsets):
        guard = MarginReference(prior, border, ~border, 14, 0.05)
        floor = np.full(shape, np.nan)
        for t, offset in zip((14.25, 14.5), offsets, strict=True):
            view = dict(prior, seen_s=np.full(shape, t), height=prior["height"] + offset)
            guard.observe(view, floor, t, 1, False)
        return floor[cell]

    early = acquired([0.02, 0.0])
    late = acquired([0.0, 0.02])
    assert early == pytest.approx(late)
    assert early == pytest.approx(-0.01)


@pytest.mark.parametrize("condition", [
    "fresh", "held", "late", "lowered", "disturbed", "unknown", "stale", "misaligned",
    "withheld", "uncertain", "changed", "outside_border", "poor_ring",
])
def test_clearance_requires_two_registered_pre_contact_margin_readings(condition):
    shape = (16, 16)
    cell = (8, 8)
    initial = {k: np.full(shape, x) for k, x in (
        ("height", 0.026), ("sigma", 0.025), ("seen_s", 13.75), ("state", CURRENT),
    )}
    initial["seen_s"][cell] = 12.3125
    if condition == "unknown":
        initial["state"][cell] = UNKNOWN
    border = np.zeros(shape, bool)
    border[cell] = condition != "outside_border"
    floor = np.full(shape, -0.024)
    floor[cell] = np.nan
    guard = MarginReference(initial, border, ~border, 14, 0.05)
    view = {k: v.copy() for k, v in initial.items()}
    view["seen_s"][:] = 14.25
    if condition == "disturbed":
        view["state"][cell] = DISTURBED
    if condition == "misaligned":
        view["height"][~border] += 0.04
    if condition == "poor_ring":
        view["state"][:6] = UNKNOWN
    if condition == "uncertain":
        view["sigma"][cell] = 0.09
    if condition == "changed":
        view["height"][cell] -= 0.09
    if condition == "withheld":
        view["seen_s"][cell] = 12.3125
    low = 0.39 if condition == "lowered" else 1.0
    assert not guard.observe(view, floor, 14.5, low, condition == "late")
    assert np.isnan(floor[cell])
    view["state"][cell] = CURRENT
    if condition != "held":
        view["seen_s"][:] = 14.625
    if condition == "stale":
        view["seen_s"][cell] = 12.3125
    guard.observe(view, floor, 14.75, 1, False)
    guard.observe(view, floor, 15, 0.09, True)
    view["seen_s"][:] = 15.125
    guard.observe(view, floor, 15.25, 1, False)
    view["seen_s"][:] = 15.375
    guard.observe(view, floor, 15.5, 1, False)
    driver = SimpleNamespace(floor=floor, blocked=None, memory=SimpleNamespace(lift_m=0.0))
    xy = (np.array(cell) + 0.5) * CELL - HALF
    Attempt.check_clearance(driver, np.array([np.r_[xy, 0.0947]]))
    if condition == "fresh":
        assert floor[cell] == pytest.approx(-0.024)
        assert driver.blocked is None
        Attempt.check_clearance(driver, np.array([np.r_[xy, -0.025]]))
        assert driver.blocked == "limit"
    else:
        assert np.isnan(floor[cell])
        assert driver.blocked == "unknown_ground"
    assert initial["seen_s"][cell] == 12.3125
    assert (floor[~np.isnan(floor)] <= -0.024).all()


def test_swing_bounded_without_track_commands():
    q = np.r_[0, LOW, 0, 0]
    assert np.allclose(targets(q, np.ones(4))[:4] - q[:4], RATE)
    assert np.array_equal(targets(np.r_[np.pi, HIGH, 1, 1], np.ones(4)), np.r_[np.pi, HIGH, 0, 0])
    assert np.array_equal(targets(q, -np.ones(4))[1:], q[1:])
    for action in (np.ones(3), np.ones(5), np.full(4, np.nan), np.full(4, 1.01)):
        with pytest.raises(ValueError):
            targets(q, action)


def test_inward_target_brakes_before_the_house():
    joint = np.array([-0.185, -0.488, 2.376, 1.557])
    driver = Driver()
    driver.samples.append(dict(joint=joint))
    driver.goal, driver.blocked = 1, None
    driver.command = np.r_[joint + [0, 0.014, 0.043, -0.025], 0, 0]
    command = driver.move(np.zeros(4))
    assert driver.blocked == "machine_clearance"
    np.testing.assert_array_equal(command, np.r_[joint, 0, 0])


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


@pytest.mark.parametrize("case", CASES)
def test_overcut_follows_the_normal_entry_before_descending_inside(case):
    patch, _ = task(Scenario(case["site"]).specification(), case["practice"])
    rows = demonstration(patch, "overcut")
    normal = demonstration(patch, "demonstrator")
    first = np.flatnonzero(np.any(rows != normal, axis=1))[0]
    assert first > round(5.75 * FPS)
    draw = rows[first : round(10.25 * FPS)]
    lip, _ = forward_kinematics(draw)
    r = lip[:, 0] * np.cos(patch.swing_rad) + lip[:, 1] * np.sin(patch.swing_rad)
    assert r.max() < patch.far_m - 0.59
    depth = patch.depth_m - 0.4 * np.maximum(0, patch.near_m - r)
    assert depth[-1] == pytest.approx(0)
    assert lip[:, 2].min() == pytest.approx(-0.24)
    assert (lip[:, 2] < -depth - patch.overdig_m).any()
    assert (abs(np.diff(draw, axis=0)) <= RATE).all()


@pytest.mark.parametrize("case", CASES)
def test_withdrawal_lifts_at_end_of_draw_before_retracting(case):
    patch, _ = task(Scenario(case["site"]).specification(), case["practice"])
    rows = demonstration(patch, "demonstrator")
    rise = rows[round(8.5 * FPS) - 1 : round(9.75 * FPS)]
    lip, _ = forward_kinematics(rise)
    angle = patch.swing_rad
    along = lip[:, 0] * np.cos(angle) + lip[:, 1] * np.sin(angle)
    assert abs(along - (patch.near_m + 0.2)).max() < 0.1
    assert np.all(np.diff(lip[:, 2]) > 0) and lip[-1, 2] == pytest.approx(0.4)
    assert (abs(np.diff(rise, axis=0)) <= RATE).all()


def test_first_four_assignments_cover_both_depths_at_both_training_sites():
    pytest.importorskip("stable_baselines3")
    from hma.local_cycle.pilot import schedule

    cases = [schedule(i, 17) for i in range(4)]
    assert [row["practice"] for row in cases] == ["shallow", "normal"] * 2
    assert {row["site"] for row in cases} == {7, 19}
    assert len({(row["site"], row["practice"]) for row in cases}) == 4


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
