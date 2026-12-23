from dataclasses import replace

import numpy as np
import pytest

from hma.extraction.control import ROW, Controller, Goal
from hma.extraction.feedback import WINDOW, Patch, measure, weigh
from hma.extraction.skill import Attempt, crop
from hma.world.dig import FPS
from hma.world.memory import CURRENT, DISTURBED, UNKNOWN
from hma.world.sensors import Sensors


def packets(count=WINDOW):
    sensors = Sensors(np.random.default_rng(42), ideal=True)
    q = np.zeros(21)
    q[3] = 1
    q[7:11] = (0, -0.68, 1.89, 1.71)
    pressure = np.zeros((6, 2))
    pressure[1, 0] = 7.2e6
    return [sensors.observe(i, q, np.zeros(20), pressure) for i in range(count)]


def test_matched_lift_requires_fresh_quiet_pressure():
    empty = packets()
    carry = packets()
    for p in carry:
        p["pressure"][1, 0] += 1.4e6
    t = WINDOW / FPS
    assert weigh(carry, empty, t).retained
    assert not weigh(empty, empty, t).retained
    assert not weigh(carry, empty, t + 1)
    assert not weigh(carry[1:] + carry[-1:], empty, t)
    for p in carry:
        p["pressure"][1, 0] -= 1.3e6
    assert not weigh(carry, empty, t).retained
    for p in carry:
        p["pressure"][1, 0] += 1.3e6
        p["velocity"][1] = 0.3
    assert not weigh(carry, empty, t)
    assert not weigh(carry, carry, t)


def test_same_prefix_and_goal_change():
    a, b = Controller(), Controller()
    goal = Goal(1, (0.0, 1.0, 1.0))
    command = np.zeros(6)
    for i, packet in enumerate(packets()):
        a.receive(packet, command, 1, i)
        b.receive(dict(packet, hidden_result=i**2), command, 1, i)
    obs = a.observe(goal)
    assert np.array_equal(obs, b.observe(goal))
    a.receive(packet, command, 1, i + 1)
    assert a.history[-1][0][-1] == 0
    assert np.array_equal(obs, b.observe(goal))
    changed = replace(goal, identifier=2, joint=(0.0, 1.0, 1.5))
    assert b.observe(changed)[11 + ROW - 1] == 0
    assert b.observe(goal)[11 + ROW - 1] == 1
    assert not np.array_equal(b.observe(changed), obs)
    with pytest.raises(ValueError):
        b.receive(packet, command, 1, 1)


PATCH = Patch(0.0, 3.8, 5.8, 0.0, 1.0, 0.22, 0.05, 0.05)


def terrain(t):
    return {
        key: np.full((400, 400), x)
        for key, x in (
            ("height", 0.0),
            ("state", CURRENT),
            ("variance", 0.00001),
            ("sigma", 0.01),
            ("seen_s", t),
        )
    }


def test_relative_net_change_and_stale_ground():
    area, border, ring = PATCH.regions()
    before = terrain(0.0)
    view = terrain(2.0)
    view["height"][area] -= PATCH.depth()[area] * 0.8

    def read(patch=PATCH):
        return measure(patch, before, view, 1, 2)

    result = read()
    assert result["status"] == "measurable"
    assert result["relative_progress"] == pytest.approx(0.8)
    assert read() == result
    assert read(replace(PATCH, depth_m=0.01))["status"] == "limit"
    view["height"][area] = -0.01
    assert read(replace(PATCH, depth_m=0.01))["status"] == "unresolved"
    view["height"][area] = -0.18
    view["height"][border] = 0.18 * area.sum() / border.sum()
    assert read()["relative_progress"] <= 1e-10
    view["height"][border] = 0.0
    view["height"][ring] = 0.08
    assert read()["status"] == "insufficient_view"
    view["height"][ring] = 0.0
    view["seen_s"][area] = 0.5
    assert read()["status"] == "insufficient_view"
    view["seen_s"][area] = 2.0
    for state in (DISTURBED, UNKNOWN):
        view["state"][area] = state
        assert read()["current_share"] == 0
        assert not crop(view, PATCH, 2)[..., 0].any()


def test_supersede_cancel_and_reset():
    driver = Attempt()
    packet = packets()[0]
    driver.receive(dict(packet, depth_time_s=0.0))
    driver.assign(1, PATCH)
    driver.act(1, np.zeros(3))
    before = driver.before
    driver.act(1, np.ones(3))
    assert driver.before is before
    driver.assign(2, replace(PATCH, depth_m=0.1))
    with pytest.raises(ValueError):
        driver.act(1, np.zeros(3))
    assert not driver.stop("cancelled")[4:].any()
    assert driver.events[-1]["reason"] == "cancelled"
    with pytest.raises(RuntimeError):
        driver.observe()
    fresh = Attempt()
    assert not fresh.control.history and fresh.goal is None


def test_held_or_cancelled_evidence_cannot_pay():
    pytest.importorskip("gymnasium")
    from hma.extraction.exercise import reward

    result = dict(status="measurable", requested_m3=0.8, relative_progress=0.25, uncertainty_m3=0.1)
    assert reward(result) == pytest.approx(0.125)
    for reason in ("insufficient_view", "not_clear", "load_unconfirmed", "unresolved", "cancelled"):
        assert reward(dict(result, status=reason)) == 0
    assert reward(dict(result, status="limit")) < 0
    assert reward(dict(result, elapsed_s=30)) == reward(dict(result, elapsed_s=15))


def test_history_balance_and_opposite_commands():
    torch = pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from hma.extraction.compare import opposite_goals
    from hma.extraction.control import READY
    from hma.extraction.features import Balanced
    from hma.extraction.reach import Reach

    control = Controller()
    for i, packet in enumerate(packets(FPS)):
        packet["joint"][1:] = READY
        control.receive(packet, np.zeros(6), 0, i)
    goal = Goal(0, tuple(READY))
    obs = control.observe(goal)
    checks = opposite_goals(None, obs, control)
    for check in checks:
        axis = check["axis"]
        delta = np.array(check["command"]) - READY
        assert np.sign(delta[axis]) == check["sign"]
        assert not np.delete(delta, axis).any()
    balanced = Balanced(Reach.observation_space)
    data = balanced(torch.from_numpy(obs)[None])
    assert data.norm().item() == pytest.approx(0.5)
    assert np.array_equal(obs, control.observe(goal))
    obs[0] = -1.4
    assert len(opposite_goals(None, obs, control)) == 6


@pytest.mark.parametrize("width", [2, 16, 32])
def test_history_is_independent_of_other_samples(width):
    torch = pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from hma.extraction.features import Balanced
    from hma.extraction.reach import Reach

    balanced = Balanced(Reach.observation_space)
    obs = torch.zeros(width, balanced.features_dim)
    history = obs[:, 11 : 11 + FPS * ROW].view(width, FPS, ROW)
    delivery = torch.arange(1, width + 1)[:, None] - torch.arange(FPS) / FPS
    history[:, :, -3] = delivery
    history[:, :, -4] = delivery - 1 / FPS
    history[:, :, -2:] = 1
    history[0, 3:] = 0
    original = obs.clone()
    single = torch.cat([balanced(row[None]) for row in obs])
    torch.testing.assert_close(balanced(obs), single)
    torch.testing.assert_close(balanced(obs.flip(0)), single.flip(0))
    torch.testing.assert_close(obs, original)
    assert not single[0, 11 + 3 * ROW : 11 + FPS * ROW].any()
    assert single[0, 11 + ROW - 3] == 0
    assert single[0, 11 + ROW - 4] < 0
    obs[1:] = 0
    torch.testing.assert_close(balanced(obs)[0], single[0])


def test_inward_target_brakes_before_the_house():
    driver = Attempt()
    packet = packets()[0]
    packet["joint"][:] = [-0.185, -0.488, 2.376, 1.557]
    driver.receive(dict(packet, depth_time_s=0.0))
    driver.assign(115, replace(PATCH, swing_rad=-0.18565))
    command = driver.act(115, np.array([0.353, 0.537, -0.246]))
    assert driver.blocked == "machine_clearance"
    np.testing.assert_array_equal(command[:4], packet["joint"])
    np.testing.assert_array_equal(driver.act(115, np.ones(3)), command)
