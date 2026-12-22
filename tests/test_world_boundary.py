"""A controller sees only instrument packets: no site, soil score or later action may reach them,
and a finished or reset rollout cannot leak into the next decision.
"""

from dataclasses import replace

import numpy as np
import pytest

from hma.world.scenario import Scenario
from hma.world.sensors import vector

pytest.importorskip("warp")

import hma.world.trials as trials
from hma.world.trials import Trials


@pytest.fixture(scope="module")
def env():
    return Trials(dx=0.1, horizon=64)


@pytest.fixture(scope="module")
def ideal():
    return Trials(dx=0.1, horizon=64, ideal=True)


def _rollout(env, job, actions, claimed=False):
    packets = [env.reset([job])[0]]
    packets += [env.step([row])[0] for row in actions]
    (result,) = env.finish(claimed=[claimed])
    return np.array([np.r_[vector(p), p["timestamp"]] for p in packets]), result


def test_hidden_site_truths_leave_every_packet_unchanged(ideal):
    site = Scenario(3)
    actions = site.commands()[:48]
    seen, result = _rollout(ideal, site, actions)
    for other in (Scenario(4), Scenario(3, "test")):
        assert other.target(0.1).tobytes() != site.target(0.1).tobytes()
        packets, hidden = _rollout(ideal, other, actions)
        np.testing.assert_array_equal(packets, seen)
        assert hidden["target_m3"] != result["target_m3"]


@pytest.mark.parametrize("delayed", [True, False])
def test_packets_never_depend_on_later_actions(env, ideal, delayed):
    world = env if delayed else ideal
    job = Scenario(6)
    actions = job.commands()[:12]
    changed = actions.copy()
    changed[8:, 0] += 0.5
    a, _ = _rollout(world, job, actions)
    b, _ = _rollout(world, job, changed)
    same = 9 + delayed
    np.testing.assert_array_equal(a[:same], b[:same])
    assert not np.array_equal(a[same], b[same])


def test_sensor_stream_is_split_from_physics_and_restarts_on_reset(env):
    job = Scenario(5)
    noisy = replace(job, sensor_seed=99)
    actions = job.commands()[:16]
    first, physics = _rollout(env, noisy, actions)
    clean, other = _rollout(env, job, actions)
    again, _ = _rollout(env, noisy, actions)
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first[:, :-1], clean[:, :-1])
    np.testing.assert_array_equal(first[:, -1], clean[:, -1])
    assert physics == other


def test_score_ends_the_rollout_and_impossible_contact_cannot_complete(env, monkeypatch):
    job = Scenario(2)
    env.reset([job])
    env.step(job.commands()[:1])
    env.finish()
    with pytest.raises(RuntimeError, match="Reset"):
        env.step(job.commands()[1:2])
    monkeypatch.setattr(trials, "score", lambda *_, **__: {"complete": True})
    env.reset([job])
    env.step(job.commands()[:1])
    (honest,) = env.finish(claimed=[True])
    assert honest["complete"] and not honest["false_finish"]
    env.reset([job])
    env.step(job.commands()[:1])
    env._screen.peak.assign(np.array([[0.06, 0.0]], np.float32))
    env.step(job.commands()[1:2])
    (row,) = env.finish(claimed=[True])
    assert row["inspect_contact"] and row["runner_tick"] == 2
    assert not row["complete"] and row["false_finish"]
