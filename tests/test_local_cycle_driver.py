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
from hma.world.memory import CELL, CONFIRM, CURRENT, DISTURBED, HALF, UNKNOWN, Memory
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


def test_margin_and_policy_grid_read_live_memory_without_a_whole_map(monkeypatch):
    patch, zone = task(Scenario(19).specification(), "normal")
    idx = grids(patch, zone)
    memory = Memory()
    border, ring = np.zeros((2, 400, 400), bool)
    border[200:206, 200:206] = ring[100] = True
    memory._z[:, 0], memory._var[:, 0], memory._seen[:, 0] = 0.026, 0.02**2, CONFIRM
    memory._held[:] = 1
    memory._time[:, 0] = np.where(border.ravel(), 12.3125, 13.75)
    initial = memory.terrain()
    whole, live = [MarginReference(initial, border, ring, 14, 0.05) for _ in range(2)]
    floors = [np.where(border, np.nan, -0.024) for _ in range(2)]
    for seen, height in ((14.25, 0.046), (14.625, 0.026)):
        memory._time[:, 0], memory._z[:, 0] = seen, height
        now, view = seen + 0.125, memory.terrain()
        with monkeypatch.context() as patched:
            patched.setattr(memory, "terrain", None)
            acquired = live.observe(memory, floors[1], now, 1, False)
            grid = surfaces(idx, initial, memory, patch.depth_m, now)
        assert acquired == whole.observe(view, floors[0], now, 1, False)
        assert floors[0].tobytes() == floors[1].tobytes()
        assert grid.tobytes() == surfaces(idx, initial, view, patch.depth_m, now).tobytes()
    assert len(acquired) == 36
    assert np.allclose(floors[1][border], 0.046 - 0.05)


def test_whole_maps_serve_only_evidence_and_the_arrival_map_is_held(monkeypatch):
    built, used = [], []
    chain = SimpleNamespace(
        contact=None, arrival=None, release=None, excavation=None, fault=None,
        inspect=lambda **_: None,
    )
    driver = SimpleNamespace(
        memory=SimpleNamespace(lift_m=0.0, terrain=lambda: built.append(object()) or built[-1]),
        tool=SimpleNamespace(points=np.ones((1, 3)), pitch=0.0),
        onboard=SimpleNamespace(_history=[(None, np.zeros(4), np.eye(3), False)]),
        margin=SimpleNamespace(observe=lambda *_: []), transfer=chain, samples=(),
        area=np.zeros((400, 400), bool), before=None, floor=None,
        patch=SimpleNamespace(outside_m=0),
        bite=None, zone=None, empty_source=None, empty_destination=None, blocked=None,
        last_low=0, last_cut_s=None, pre=None, pre_s=None, log=[],
    )

    def measure(patch, before, view, *_):
        used.append(view)
        return dict(status="measurable")

    monkeypatch.setattr("hma.local_cycle.driver.weigh", lambda *_: None)
    monkeypatch.setattr("hma.local_cycle.driver.measure", measure)
    monkeypatch.setattr(
        "hma.local_cycle.driver.deposit", lambda zone, pre, view, *_: used.append((pre, view))
    )

    def step(tick, event=None):
        built.clear()
        used.clear()
        chain.observe = lambda sample: event and setattr(chain, event, sample)
        driver.tick = tick
        Driver.update_evidence(driver)
        return len(built)

    assert step(480) == 0
    assert step(512, "contact") == 1 and used == built * 2
    assert step(513) == 0
    assert step(516, "arrival") == 1 and not used
    (arrived,) = built
    assert driver.pre is arrived
    assert step(520) == 0
    assert step(521, "release") == 0
    assert step(524) == 1 and used == [(arrived, built[0])]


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
