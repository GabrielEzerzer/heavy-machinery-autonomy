import itertools
from dataclasses import replace

import numpy as np
import pytest

from hma.train.scene import EVENTS, HISTORY, TO_GO_SCALE, PropScene, conditions, end_reward
from hma.train.task import DEV_BASE, Settings, TurnSettings
from hma.train.turn import TurnScene

SEED = DEV_BASE + 3
STACKED = HISTORY * PropScene.frame
TO_GO = replace(Settings(), time_to_go=True)
END = replace(Settings(), end_term=True)


def expected_to_go(task, k):
    return np.maximum(np.array(task.schedule) - k * 0.1, 0.0) / TO_GO_SCALE


def test_time_to_go_counts_down_to_each_event_of_the_schedule_and_stops_at_zero():
    scene = PropScene(1, "nominal", settings=TO_GO)
    obs = scene.reset(0, SEED)
    task = scene.tasks[0]
    rest, start = task.rest, task.rest + task.ramp_up
    assert task.schedule == (rest, start, start + task.hold, start + task.hold + task.ramp_down,
                             task.length - task.final, task.length)
    assert obs.shape == (STACKED + EVENTS,) == scene.bounds(TO_GO)[0].shape
    assert np.array_equal(obs[STACKED:], np.array(task.schedule) / TO_GO_SCALE)
    k, done = 0, False
    while not done:
        obs, _, ended, _ = scene.step(np.zeros((1, 4)))
        k, done = k + 1, bool(ended[0])
        assert np.allclose(obs[0, STACKED:], expected_to_go(task, k), atol=1e-12)
        assert np.all(obs[0, STACKED:] <= scene.bounds(TO_GO)[1][STACKED:])
    assert np.array_equal(obs[0, STACKED:], np.zeros(EVENTS))

    obs = scene.reset(0, SEED + 1)
    assert scene.tasks[0] != task
    assert np.array_equal(obs[STACKED:], np.array(scene.tasks[0].schedule) / TO_GO_SCALE)


def test_time_to_go_survives_a_snapshot_and_leaves_the_rest_of_the_observation_unchanged():
    plain, timed = PropScene(1, "nominal"), PropScene(1, "nominal", settings=TO_GO)
    first = (plain.reset(0, SEED), timed.reset(0, SEED))
    assert np.array_equal(first[0], first[1][:STACKED])
    for _ in range(45):
        a, ra, _, _ = plain.step(np.zeros((1, 4)))
        b, rb, _, _ = timed.step(np.zeros((1, 4)))
        assert np.array_equal(a[0], b[0, :STACKED]) and np.array_equal(ra, rb)
    assert b[0, STACKED] == 0.0 < b[0, STACKED + 1]
    saved = timed.snapshot()
    other = PropScene(1, "nominal", settings=TO_GO)
    other.reset(0, SEED + 5)
    other.restore(saved)
    assert np.array_equal(other.observation(0), b[0])
    assert np.allclose(other.observation(0)[STACKED:], expected_to_go(timed.tasks[0], 45),
                       atol=1e-12)
    with pytest.raises(ValueError, match="different settings"):
        plain.restore(saved)


@pytest.mark.train_extra
def test_a_restored_environment_hands_back_the_time_to_go_it_was_saved_with():
    from hma.train.vec import SceneVecEnv

    env = SceneVecEnv(2, "nominal", "residual", 0, TO_GO)
    assert env.observation_space.shape == (STACKED + EVENTS,)
    env.reset()
    for _ in range(12):
        env.step_async(np.zeros((2, 4)))
        last = env.step_wait()[0]
    saved = env.snapshot()
    other = SceneVecEnv(2, "nominal", "residual", 7, TO_GO)
    other.reset()
    restored = other.restore(saved)
    assert np.array_equal(restored, last)
    for i in range(2):
        assert np.allclose(restored[i, STACKED:], expected_to_go(env.scene.tasks[i], 12))


def test_the_turning_task_refuses_both_options():
    for option in ("time_to_go", "end_term"):
        with pytest.raises(ValueError, match="propping task only"):
            TurnScene(1, "nominal", settings=replace(TurnSettings(), **{option: True}))


def _outcomes():
    s = Settings()
    scene = PropScene(1, "nominal")
    scene.reset(0, SEED)
    scene.hold_steps[0] = 1000
    grid = itertools.product((0.0, 0.5, 0.79, 0.8, 0.9, 1.0), (0.0, 0.1, 0.2999, 0.3, 0.45, 1.0),
                             (False, True), (True, False), (0.0, 0.3, 0.5, 0.8, 1.5),
                             (0.0, 0.01, 0.0199, 0.02, 0.05))
    for share, landing, bucket, front, carried, speed in grid:
        scene.in_band[0], scene.landing[0] = round(share * 1000), landing
        yield s, scene.outcome(0, None, 0.0, carried, speed, bucket, front)


def test_every_passing_episode_earns_more_from_the_end_term_than_every_failing_one():
    passing, failing = [], []
    for s, info in _outcomes():
        term = end_reward(END, info)
        assert term >= 0.0
        assert all(ok for _, ok, _ in conditions(s, info)) == info["passed"]
        (passing if info["passed"] else failing).append(term)
    assert passing and failing
    assert min(passing) > max(failing)
    assert min(passing) >= END.end_bonus


@pytest.mark.parametrize("field, near, far", [("hold_share", 0.7, 0.4), ("landing", 0.35, 0.55),
                                              ("front_carried", 0.4, 0.1),
                                              ("front_speed", 0.025, 0.035)])
def test_a_narrower_miss_earns_more_than_a_wider_one(field, near, far):
    base = {"cause": None, "hold_share": 0.95, "landing": 0.05, "bucket_down": False,
            "front_down": True, "front_carried": 0.9, "front_speed": 0.001}
    clean = end_reward(END, base)
    near_term = end_reward(END, {**base, field: near})
    far_term = end_reward(END, {**base, field: far})
    assert clean > near_term > far_term >= 0.0
    assert clean - near_term > END.end_bonus


def test_no_condition_moves_the_end_term_by_more_than_its_margin_weight():
    base = {"cause": None, "hold_share": 0.8, "landing": 0.0, "bucket_down": False,
            "front_down": True, "front_carried": 0.5, "front_speed": 0.0}
    worst = {"hold_share": 0.0, "landing": 10.0, "bucket_down": True, "front_down": False,
             "front_carried": 0.0, "front_speed": 10.0}
    best = {"hold_share": 1.0, "landing": 0.0, "bucket_down": False, "front_down": True,
            "front_carried": 5.0, "front_speed": 0.0}
    for field in worst:
        failing = {"landing": 1.0} if field == "hold_share" else {"hold_share": 0.0}
        spread = (end_reward(END, {**base, **failing, field: best[field]})
                  - end_reward(END, {**base, **failing, field: worst[field]}))
        assert spread == pytest.approx(END.end_margin)


def test_the_end_term_is_paid_once_at_the_scheduled_end_and_agrees_with_the_score():
    seeds = [DEV_BASE + 4, DEV_BASE + 6]
    plain, paid = PropScene(2, "nominal"), PropScene(2, "nominal", settings=END)
    for i, seed in enumerate(seeds):
        plain.reset(i, seed)
        paid.reset(i, seed)
    finished: dict[int, tuple] = {}
    while len(finished) < len(seeds):
        a, ra, da, ia = plain.step(np.zeros((2, 4)))
        b, rb, db, ib = paid.step(np.zeros((2, 4)))
        assert np.array_equal(a, b) and np.array_equal(da, db)
        for i in range(2):
            if i in finished:
                continue
            if da[i]:
                finished[i] = (ia[i], ib[i], ra[i], rb[i])
            else:
                assert ra[i] == rb[i]
        for i in np.flatnonzero(da):
            plain.reset(int(i), seeds[int(i)])
            paid.reset(int(i), seeds[int(i)])
    verdicts = set()
    for scored, info, before, after in finished.values():
        assert {k: v for k, v in scored.items() if k != "truncated"} == {
            k: v for k, v in info.items() if k != "truncated"}
        if info["cause"] is not None:
            assert before == after == 0.0 and not info["truncated"]
            continue
        term = end_reward(END, info)
        assert after - before == pytest.approx(term)
        assert (term >= END.end_bonus) == scored["passed"]
        assert scored["truncated"] and not info["truncated"]
        verdicts.add(scored["passed"])
    assert verdicts == {True, False}
