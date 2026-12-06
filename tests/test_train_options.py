import csv
import itertools
import json
import math
import pickle
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from hma.machine import machine_prefix
from hma.train.evaluate import config_settings, read_config
from hma.train.scene import (
    EVENTS,
    FRAME,
    HISTORY,
    TO_GO_SCALE,
    PropScene,
    _wrap,
    conditions,
    end_reward,
    fast_lowering,
    gentle_error,
    hold_count,
    hold_reward,
    reward,
)
from hma.train.task import DEV_BASE, Settings, TurnSettings
from hma.train.turn import ACTIONS, TURN_EVENTS, TurnScene, _heading, turn_conditions

SEED = DEV_BASE + 3
VALVES = 4
STACKED = HISTORY * PropScene.frame
TO_GO = replace(Settings(), time_to_go=True)
END = replace(Settings(), time_to_go=True, end_term=True)
SETTLE = replace(END, settle_pay=True)
LOSS = replace(END, pay_at_loss=True)
GENTLE = replace(END, gentle_lowering=True)
HOLD = replace(TurnSettings(), hold_heading=True)
FUSED = replace(TurnSettings(), fused_heading=True)
HEADING_TO_GO = [frame * TurnScene.frame + FRAME + 3 for frame in range(HISTORY)]
DRAWN_SEED = DEV_BASE + 2
TURN_TO_GO = replace(TurnSettings(), time_to_go=True)
TURN_END = replace(TURN_TO_GO, end_term=True)
TURN_STACKED = HISTORY * TurnScene.frame
TURN_REFUSED = ("settle_pay",)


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


def test_the_turning_task_refuses_settle_pay(tmp_path):
    for options in [{name: True} for name in TURN_REFUSED] + [dict.fromkeys(TURN_REFUSED, True)]:
        settings = replace(TURN_END, **options)
        with pytest.raises(ValueError, match="propping task only"):
            TurnScene(1, "nominal", settings=settings)
        with pytest.raises(ValueError, match="propping task only"):
            TurnScene.bounds(settings)
        for timed in ({}, {"time_to_go": True, "end_term": True}):
            config = {"task": "turn", "scale": 0.3, "mode": "residual", **timed, **options}
            (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
            with pytest.raises(ValueError, match="propping task only"):
                read_config(tmp_path)


@pytest.mark.train_extra
def test_the_turning_observation_space_with_time_to_go_holds_its_eight_events():
    from hma.train.vec import spaces_for

    obs, _ = spaces_for("turn", TURN_TO_GO)
    assert obs.shape == (TURN_STACKED + TURN_EVENTS,) == (623,)
    assert np.array_equal(obs.low[TURN_STACKED:], np.zeros(TURN_EVENTS))
    assert np.allclose(obs.high[TURN_STACKED:], TurnSettings().longest / TO_GO_SCALE)
    assert spaces_for("turn")[0].shape == (TURN_STACKED,)
    with pytest.raises(ValueError, match="propping task only"):
        spaces_for("turn", replace(TURN_END, settle_pay=True))


@pytest.mark.train_extra
def test_train_refuses_settle_pay_on_the_turning_task(tmp_path):
    from hma.train.__main__ import main

    with pytest.raises(SystemExit, match="prop task only"):
        main(["train", "--out", str(tmp_path / "run"), "--task", "turn", "--time-to-go",
              "--end-term", "--settle-pay", "--smoke"])


def test_the_end_term_without_time_to_go_is_refused_by_the_scene_and_in_a_checkpoint(tmp_path):
    with pytest.raises(ValueError, match="needs time to go"):
        PropScene(1, "nominal", settings=replace(Settings(), end_term=True))
    config = {"scale": 0.3, "mode": "residual", "time_to_go": False, "end_term": True}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="end term without time to go"):
        read_config(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({**config, "time_to_go": True}),
                                          encoding="utf-8")
    assert read_config(tmp_path)["end_term"]


@pytest.mark.train_extra
def test_train_refuses_the_end_term_without_time_to_go(tmp_path):
    from hma.train.__main__ import main

    with pytest.raises(SystemExit, match="--end-term needs --time-to-go"):
        main(["train", "--out", str(tmp_path / "run"), "--end-term", "--smoke"])


def test_settle_pay_without_the_end_term_is_refused_by_the_scene_and_in_a_checkpoint(tmp_path):
    with pytest.raises(ValueError, match="needs the end term"):
        PropScene(1, "nominal", settings=replace(TO_GO, settle_pay=True))
    config = {"scale": 0.3, "mode": "residual", "time_to_go": True, "end_term": False,
              "settle_pay": True}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="settle pay without the end term"):
        read_config(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({**config, "end_term": True}),
                                          encoding="utf-8")
    assert config_settings(read_config(tmp_path)).settle_pay
    del config["settle_pay"]
    (tmp_path / "config.json").write_text(json.dumps({**config, "end_term": True}),
                                          encoding="utf-8")
    assert not config_settings(read_config(tmp_path)).settle_pay


@pytest.mark.train_extra
def test_train_refuses_settle_pay_without_the_end_term(tmp_path):
    from hma.train.__main__ import main

    with pytest.raises(SystemExit, match="--settle-pay needs --end-term"):
        main(["train", "--out", str(tmp_path / "run"), "--time-to-go", "--settle-pay", "--smoke"])


@pytest.mark.train_extra
def test_train_refuses_an_output_folder_whose_curve_has_other_columns(tmp_path):
    from hma.train.__main__ import curve_header, main

    with open(tmp_path / "curve.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(curve_header(False))
    with pytest.raises(SystemExit, match="other columns"):
        main(["train", "--out", str(tmp_path), "--time-to-go", "--end-term", "--smoke"])


@pytest.mark.parametrize("field", ["hold_share", "landing", "carry", "still"])
def test_a_bound_with_no_room_on_one_side_still_gives_a_verdict_and_a_margin(field):
    s = replace(Settings(), **{field: 1.0 if field == "hold_share" else 0.0})
    for share, landing, carried, speed in itertools.product((0.0, 0.5, 1.0), (0.0, 0.2, 0.5),
                                                            (0.0, 0.5, 1.0), (0.0, 0.01, 0.05)):
        info = {"cause": None, "hold_share": share, "landing": landing, "bucket_down": False,
                "front_down": True, "front_carried": carried, "front_speed": speed}
        checks = conditions(s, info)
        assert [ok for _, ok, _ in checks[1:3]] + [ok for _, ok, _ in checks[5:]] == [
            share >= s.hold_share, landing < s.landing, carried >= s.carry, speed < s.still]
        assert all(-1.0 <= margin <= 1.0 for _, _, margin in checks)
        assert all(margin >= 0.0 if ok else margin <= 0.0 for _, ok, margin in checks)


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


def test_settle_pay_splits_the_end_term_of_every_outcome_into_two_payments_with_the_same_sum():
    kinds = set()
    for s, info in _outcomes():
        held = info["hold_share"] >= s.hold_share
        hold = hold_reward(SETTLE, info["hold_share"])
        split = hold + end_reward(SETTLE, info, hold)
        assert split == pytest.approx(end_reward(END, info), abs=1e-12)
        assert hold + end_reward(SETTLE, {**info, "cause": "tilt"}, hold) == 0.0
        assert end_reward(SETTLE, {**info, "cut_short": True}, hold) == 0.0
        for ended in ({"cause": "tilt"}, {"cut_short": True}):
            assert end_reward(SETTLE, {**info, **ended}) == 0.0
        kinds.add((info["passed"], held))
    assert kinds == {(True, True), (False, True), (False, False)}
    clean = {"cause": None, "hold_share": 1.0, "landing": 0.0, "bucket_down": False,
             "front_down": True, "front_carried": 1.0, "front_speed": 0.0}
    hold = hold_reward(SETTLE, 1.0)
    assert hold == SETTLE.end_bonus / 2.0 + SETTLE.end_margin
    assert end_reward(SETTLE, clean, hold) == SETTLE.end_bonus / 2.0 + 5 * SETTLE.end_margin


def test_settle_pay_takes_the_hold_part_back_from_an_early_end_but_not_from_a_cut_short_one():
    scene = PropScene(2, "nominal", settings=SETTLE)
    for i, seed in enumerate((DEV_BASE + 6, DEV_BASE + 5)):
        scene.reset(i, seed)
    while not all(scene.hold_over(i, scene.k[i]) for i in range(2)):
        _, reward, done, _ = scene.step(np.zeros((2, 4)))
        assert not done.any()
    paid = scene.settled.copy()
    assert np.array_equal(paid, [hold_reward(SETTLE, scene.hold_share(i)) for i in range(2)])
    assert paid.min() > 0.0
    scene.data.xfrc_applied[scene.model.body(machine_prefix(0) + "bucket").id, 2] = 1e30
    _, reward, done, info = scene.step(np.zeros((2, 4)))
    assert done.all()
    assert info[0]["cause"] == "unstable" and info[1]["cut_short"]
    assert reward[0] == -paid[0] and reward[1] == 0.0
    assert [i["end_term"] for i in info] == [0.0, paid[1]]

    scene.data.xfrc_applied[:] = 0.0
    for i, seed in enumerate((DEV_BASE + 6, DEV_BASE + 5)):
        scene.reset(i, seed)
    for _ in range(2):
        scene.step(np.zeros((2, 4)))
    assert not scene.hold_over(0, scene.k[0])
    scene.data.xfrc_applied[scene.model.body(machine_prefix(0) + "bucket").id, 2] = 1e30
    _, reward, done, info = scene.step(np.zeros((2, 4)))
    assert done.all() and info[0]["cause"] == "unstable"
    assert reward[0] == 0.0 and info[0]["end_term"] == 0.0


def _run_out(scene, seeds):
    rewards, ends = [], {}
    while len(ends) < scene.n:
        _, reward, done, info = scene.step(np.zeros((scene.n, 4)))
        rewards.append(reward)
        for i in np.flatnonzero(done):
            ends.setdefault(int(i), info[i]["end_term"])
            scene.reset(int(i), seeds[i])
    return np.array(rewards), ends


def test_settle_pay_survives_a_snapshot_taken_after_the_hold_payment():
    seeds = (DEV_BASE + 6, DEV_BASE + 5)
    scene = PropScene(2, "nominal", settings=SETTLE)
    for i, seed in enumerate(seeds):
        scene.reset(i, seed)
    while not all(scene.hold_over(i, scene.k[i]) for i in range(2)):
        scene.step(np.zeros((2, 4)))
    assert scene.settled.min() > 0.0
    saved = scene.snapshot()
    other = PropScene(2, "nominal", settings=SETTLE)
    for i in range(2):
        other.reset(i, SEED + i)
    other.restore(saved)
    first, second = _run_out(scene, seeds), _run_out(other, seeds)
    assert np.array_equal(first[0], second[0])
    assert first[1] == second[1]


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


def test_an_early_end_and_a_cut_short_episode_earn_nothing_from_the_end_term():
    clean = {"cause": None, "hold_share": 1.0, "landing": 0.0, "bucket_down": False,
             "front_down": True, "front_carried": 1.0, "front_speed": 0.0}
    assert end_reward(END, clean) == END.end_bonus + 6 * END.end_margin
    assert end_reward(END, {**clean, "cause": "tilt"}) == 0.0
    assert end_reward(END, {**clean, "cut_short": True}) == 0.0

    early = PropScene(1, "nominal", mode="direct", settings=END)
    early.reset(0, DEV_BASE)
    done = [False]
    while not done[0]:
        _, reward, done, info = early.step(np.array([[0.0, 1.0, 0.0, 0.0]]))
    assert info[0]["cause"] == "tilt" and reward[0] == 0.0 and info[0]["end_term"] == 0.0
    assert not info[0]["truncated"]

    scene = PropScene(3, "nominal", settings=END)
    for i in range(3):
        scene.reset(i, SEED + i)
    for _ in range(2):
        scene.step(np.zeros((3, 4)))
    scene.data.xfrc_applied[scene.model.body(machine_prefix(1) + "bucket").id, 2] = 1e30
    _, reward, done, info = scene.step(np.zeros((3, 4)))
    assert done.all() and np.all(reward == 0.0)
    assert info[1]["cause"] == "unstable" and not info[1]["truncated"]
    for i in (0, 2):
        assert info[i]["cut_short"] and info[i]["truncated"]
    assert [i["end_term"] for i in info] == [0.0, 0.0, 0.0]


@pytest.mark.train_extra
def test_the_end_term_is_paid_once_at_the_scheduled_end_and_kept_out_of_the_logged_return():
    from hma.train.vec import SceneVecEnv

    seeds = [DEV_BASE + 4, DEV_BASE + 6]
    plain = SceneVecEnv(2, "nominal", "residual", 0, TO_GO, seeds=seeds)
    paid = SceneVecEnv(2, "nominal", "residual", 0, END, seeds=seeds)
    assert np.array_equal(plain.reset(), paid.reset())
    finished: dict[int, tuple] = {}
    while len(finished) < len(seeds):
        for env in (plain, paid):
            env.step_async(np.zeros((2, 4)))
        a, ra, da, ia = plain.step_wait()
        b, rb, db, ib = paid.step_wait()
        assert np.array_equal(a, b) and np.array_equal(da, db)
        for i in range(2):
            if i in finished:
                continue
            if da[i]:
                finished[i] = (ia[i], ib[i], ra[i], rb[i])
            else:
                assert ra[i] == rb[i]
    skip = ("truncated", "TimeLimit.truncated", "end_term", "episode", "terminal_observation")
    verdicts = set()
    for scored, info, before, after in finished.values():
        assert "end_term" not in scored and info["cause"] is None
        assert {k: v for k, v in scored.items() if k not in skip} == {
            k: v for k, v in info.items() if k not in skip}
        assert np.array_equal(scored["terminal_observation"], info["terminal_observation"])
        term = end_reward(END, info)
        assert info["end_term"] == term
        assert after - before == pytest.approx(term, abs=1e-4)
        assert info["episode"]["l"] == scored["episode"]["l"]
        assert info["episode"]["r"] == pytest.approx(scored["episode"]["r"], abs=1e-9)
        assert (term >= END.end_bonus) == scored["passed"]
        assert scored["TimeLimit.truncated"] and not info["TimeLimit.truncated"]
        verdicts.add(scored["passed"])
    assert verdicts == {True, False}


@pytest.mark.train_extra
def test_settle_pay_pays_the_hold_part_once_when_the_hold_ends_and_keeps_it_out_of_the_return():
    from hma.train.vec import SceneVecEnv

    seeds = [DEV_BASE + 4, DEV_BASE + 6]
    plain = SceneVecEnv(2, "nominal", "residual", 0, END, seeds=seeds)
    settle = SceneVecEnv(2, "nominal", "residual", 0, SETTLE, seeds=seeds)
    assert np.array_equal(plain.reset(), settle.reset())
    scene, k = settle.scene, [0, 0]
    paid: dict[int, tuple] = {}
    finished: dict[int, tuple] = {}
    while len(finished) < len(seeds):
        before = scene.hold_steps.copy()
        for env in (plain, settle):
            env.step_async(np.zeros((2, 4)))
        a, ra, da, ia = plain.step_wait()
        b, rb, db, ib = settle.step_wait()
        assert np.array_equal(a, b) and np.array_equal(da, db)
        for i in range(2):
            if i in finished:
                continue
            k[i] += 1
            if da[i]:
                finished[i] = (ia[i], ib[i], rb[i] - ra[i])
            elif scene.hold_over(i, k[i]) and not scene.hold_over(i, k[i] - 1):
                assert i not in paid and scene.hold_steps[i] > before[i]
                paid[i] = (rb[i] - ra[i], scene.hold_share(i), int(scene.hold_steps[i]))
            else:
                assert ra[i] == rb[i]
                if i in paid:
                    assert int(scene.hold_steps[i]) == paid[i][2]
    verdicts = set()
    for i, (scored, info, last) in finished.items():
        gap, share, _ = paid[i]
        assert info["cause"] is None and info["hold_share"] == share
        hold = hold_reward(SETTLE, share)
        rest = end_reward(SETTLE, info, hold)
        assert gap == pytest.approx(hold, abs=1e-4)
        assert last == pytest.approx(rest - end_reward(END, info), abs=1e-4)
        assert info["end_term"] == pytest.approx(hold + rest, abs=1e-12)
        assert info["end_term"] == pytest.approx(scored["end_term"], abs=1e-12)
        assert info["episode"]["r"] == pytest.approx(scored["episode"]["r"], abs=1e-9)
        assert info["episode"]["l"] == scored["episode"]["l"] == k[i]
        verdicts.add(info["passed"])
    assert verdicts == {True, False}


@pytest.mark.train_extra
@pytest.mark.parametrize("end_term", [False, True])
def test_the_curve_logs_the_end_term_in_its_own_column_only_when_it_is_on(tmp_path, end_term):
    from hma.train.__main__ import _curve_callback

    curve = _curve_callback(tmp_path, None, 0, lambda: None, end_term)
    done = {"passed": True, "tilt_error": 0.0, "cause": None}
    paid = [{"end_term": 30.0}, {"end_term": 26.0}] if end_term else [{}, {}]
    curve.finished = [{**done, "episode": {"r": r, "l": 345}, **extra}
                      for r, extra in zip((200.0, 180.0), paid, strict=True)]
    curve._on_rollout_end()
    curve.file.close()
    header, row = list(csv.reader(open(tmp_path / "curve.csv", encoding="utf-8")))
    assert header[:8] == ["timesteps", "seconds", "episodes", "mean_return", "pass_rate",
                          "tilt_error_deg", "early_end_share", "collect_share"]
    assert header[8:] == (["mean_end_term"] if end_term else [])
    assert float(row[3]) == 190.0
    assert row[8:] == (["28.0"] if end_term else [])


@pytest.mark.train_extra
def test_an_empty_curve_file_gets_its_header(tmp_path):
    from hma.train.__main__ import _curve_callback, curve_header

    (tmp_path / "curve.csv").write_bytes(b"")
    curve = _curve_callback(tmp_path, None, 0, lambda: None, True)
    curve.file.close()
    assert list(csv.reader(open(tmp_path / "curve.csv", encoding="utf-8"))) == [curve_header(True)]


@pytest.mark.train_extra
def test_a_checkpoint_with_both_options_scores_and_resumes_with_one_curve_header(tmp_path):
    from hma.train.__main__ import main

    run, rollout = tmp_path / "run", ["--procs", "1", "--machines", "1"]
    main(["train", "--out", str(run), "--time-to-go", "--end-term", "--settle-pay", "--steps",
          "350", "--batch", "70", *rollout])
    config = json.loads((run / "checkpoint" / "config.json").read_text(encoding="utf-8"))
    assert config["time_to_go"] and config["end_term"] and config["settle_pay"]
    main(["score", "--out", str(tmp_path / "score"), "--checkpoint", str(run / "checkpoint"),
          "--dev-size", "1", *rollout])
    rows = list(csv.DictReader(open(tmp_path / "score" / "score_nominal.csv", encoding="utf-8")))
    assert len(rows) == 2 and rows[0]["controller"] != rows[1]["controller"]
    main(["train", "--out", str(run), "--resume", "--steps", "700", *rollout])
    header, *lines = list(csv.reader(open(run / "curve.csv", encoding="utf-8")))
    assert header[-1] == "mean_end_term" and len(header) == 9
    assert [int(line[0]) for line in lines] == [350, 700]
    assert all(len(line) == len(header) and float(line[-1]) >= 0.0 for line in lines)


def charged_heading(scene, before, after):
    task = scene.tasks[0]
    end = task.turn_span[1]
    times = end + scene.dt * np.arange(-5, scene.steps - 5)[None, :]
    scene._prepare(times, np.zeros((1, ACTIONS)))
    for step, t in enumerate(times[0]):
        angle = scene.heading0[0] + (before if t < end else after)
        c, s = np.cos(angle), np.sin(angle)
        rot = np.array([[[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]])
        scene._watch(step, rot, np.zeros(1), np.zeros(1))
    return float(scene._tracked[0])


def test_holding_the_heading_makes_a_heading_fix_after_the_turn_cost_instead_of_pay():
    charged = {}
    for name, settings in (("off", TurnSettings()), ("on", HOLD)):
        scene = TurnScene(1, "nominal", settings=settings)
        scene.reset(0, SEED)
        goal = scene.tasks[0].heading
        for case, before, after in (("full", goal, goal), ("short", 0.94 * goal, 0.94 * goal),
                                    ("fixed", 0.94 * goal, goal)):
            charged[name, case] = charged_heading(scene, before, after)
    assert charged["off", "fixed"] < charged["off", "short"]
    assert charged["on", "fixed"] > charged["on", "short"]
    assert charged["on", "full"] < charged["on", "short"]
    assert charged["on", "short"] == pytest.approx(charged["off", "short"], rel=1e-12)
    assert charged["on", "full"] == pytest.approx(charged["off", "full"], rel=1e-12)


def test_holding_the_heading_leaves_the_rewards_alone_until_the_turn_ends():
    plain, held = TurnScene(1, "nominal"), TurnScene(1, "nominal", settings=HOLD)
    plain.reset(0, SEED)
    held.reset(0, SEED)
    end = plain.tasks[0].turn_span[1]
    while plain.k[0] * plain.period + plain.period <= end:
        a, ra, _, _ = plain.step(np.zeros((1, ACTIONS)))
        b, rb, _, _ = held.step(np.zeros((1, ACTIONS)))
        assert np.array_equal(a, b) and np.array_equal(ra, rb)
    for _ in range(5):
        _, ra, _, _ = plain.step(np.zeros((1, ACTIONS)))
        _, rb, _, _ = held.step(np.zeros((1, ACTIONS)))
    assert not np.array_equal(ra, rb)
    assert held.turn_heading[0] != 0.0 == plain.turn_heading[0]


def test_the_propping_task_refuses_the_held_heading(tmp_path):
    with pytest.raises(ValueError, match="turning task only"):
        PropScene(1, "nominal", settings=replace(Settings(), hold_heading=True))
    with pytest.raises(ValueError, match="turning task only"):
        PropScene.bounds(replace(Settings(), hold_heading=True))
    for task in ({}, {"task": "prop"}):
        config = {"scale": 0.3, "mode": "residual", "hold_heading": True, **task}
        (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
        with pytest.raises(ValueError, match="turning task only"):
            read_config(tmp_path)
    config = {"task": "turn", "scale": 0.3, "mode": "residual", "hold_heading": True}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    assert read_config(tmp_path)["hold_heading"]
    assert TurnScene(1, "nominal", settings=HOLD).obs_size == TurnScene(1, "nominal").obs_size


@pytest.mark.train_extra
def test_train_refuses_the_held_heading_on_the_propping_task(tmp_path):
    from hma.train.__main__ import main

    with pytest.raises(SystemExit, match="turn task only"):
        main(["train", "--out", str(tmp_path / "run"), "--hold-heading", "--smoke"])


@pytest.mark.train_extra
def test_a_checkpoint_with_the_held_heading_keeps_it_through_a_resume(tmp_path):
    from hma.train.__main__ import main

    run, rollout = tmp_path / "run", ["--procs", "1", "--machines", "1"]
    main(["train", "--out", str(run), "--task", "turn", "--hold-heading", "--steps", "400",
          "--batch", "80", *rollout])
    config = read_config(run / "checkpoint")
    assert config["hold_heading"] and config_settings(config, "turn").hold_heading
    main(["train", "--out", str(run), "--resume", "--steps", "800", *rollout])
    config = read_config(run / "checkpoint")
    assert config["timesteps"] == 800
    assert config["hold_heading"] and config_settings(config, "turn").hold_heading


def recorded_baseline(scene):
    seen, original = [], scene.baseline

    def baseline():
        out = original()
        seen.append(out.copy())
        return out

    scene.baseline = baseline
    return seen


def drive_through_the_turn(settings, action, seeds=(SEED, SEED + 4)):
    scene = TurnScene(len(seeds), "nominal", settings=settings)
    for slot, seed in enumerate(seeds):
        scene.reset(slot, seed)
    seen = recorded_baseline(scene)
    spans = np.array([task.turn_span for task in scene.tasks])
    steps = []
    while scene.k[0] * scene.period < spans[:, 1].max() + 3 * scene.period:
        k = int(scene.k[0])
        times = (k * scene.steps + np.arange(1, scene.steps + 1)) * scene.dt
        _, _, done, _ = scene.step(action)
        assert not done.any()
        inside = [bool(np.all((times >= start) & (times < end))) for start, end in spans]
        assert inside == [bool(row.all()) for row in scene._in_turn]
        steps.append((inside, seen[-1].copy(), scene.sent.copy()))
    return scene, steps


@pytest.mark.parametrize("centred", [False, True])
@pytest.mark.parametrize("on", [False, True])
def test_tracks_in_turn_sends_the_baseline_track_commands_outside_the_turn_only_when_on(on,
                                                                                        centred):
    action = np.tile([0.02, -0.02, 0.01, 0.0, 0.4, -0.4], (2, 1))
    settings = replace(TurnSettings(), tracks_in_turn=on, centred_base=centred)
    scene, steps = drive_through_the_turn(settings, action)
    assert sum(inside[0] != inside[1] for inside, _, _ in steps) >= 8
    gain = scene.settings.smoothing
    for slot in range(2):
        smooth = np.zeros(ACTIONS)
        restarts = 0
        for k, (inside, base, sent) in enumerate(steps):
            smooth = smooth + gain * (action[slot] - smooth)
            if on and not inside[slot]:
                smooth[VALVES:] = 0.0
            expected = np.clip(base[slot] + scene.settings.scale * smooth, -1.0, 1.0)
            assert np.array_equal(sent[slot], expected)
            if on and not inside[slot]:
                assert np.array_equal(sent[slot, VALVES:], base[slot, VALVES:])
            if on and inside[slot] and k and not steps[k - 1][0][slot]:
                restarts += 1
                assert np.array_equal(smooth[VALVES:], gain * action[slot, VALVES:])
        outside = [(base[slot], sent[slot]) for inside, base, sent in steps if not inside[slot]]
        assert any(inside[slot] for inside, _, _ in steps) and outside
        assert restarts == int(on)
        differs = [not np.array_equal(sent[VALVES:], base[VALVES:]) for base, sent in outside]
        assert all(differs) != on


def test_tracks_in_turn_leaves_zero_track_corrections_and_the_valves_alone():
    plain = TurnScene(1, "nominal")
    masked = TurnScene(1, "nominal", settings=replace(TurnSettings(), tracks_in_turn=True))
    plain.reset(0, SEED)
    masked.reset(0, SEED)
    actions = np.random.default_rng(3).uniform(-0.3, 0.3, (200, 1, ACTIONS))
    actions[..., VALVES:] = 0.0
    for action in actions:
        a, ra, da, _ = plain.step(action)
        b, rb, db, _ = masked.step(action)
        assert np.array_equal(a, b) and np.array_equal(ra, rb) and np.array_equal(da, db)
        if da[0]:
            break
    assert plain.turn_started[0]


def test_tracks_in_turn_is_refused_for_propping_and_direct_mode_and_read_from_config(tmp_path):
    with pytest.raises(ValueError, match="turning task only"):
        PropScene(1, "nominal", settings=replace(Settings(), tracks_in_turn=True))
    with pytest.raises(ValueError, match="turning task only"):
        PropScene.bounds(replace(Settings(), tracks_in_turn=True))
    with pytest.raises(ValueError, match="residual mode only"):
        TurnScene(1, "nominal", "direct", settings=replace(TurnSettings(), tracks_in_turn=True))
    config = {"task": "turn", "scale": 0.3, "mode": "direct", "tracks_in_turn": True}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="residual mode only"):
        read_config(tmp_path)
    for task in ({}, {"task": "prop"}):
        config = {"scale": 0.3, "mode": "residual", "tracks_in_turn": True, **task}
        (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
        with pytest.raises(ValueError, match="turning task only"):
            read_config(tmp_path)
    config = {"task": "turn", "scale": 0.3, "mode": "residual", "tracks_in_turn": True}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    assert config_settings(read_config(tmp_path), "turn").tracks_in_turn
    del config["tracks_in_turn"]
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    assert not config_settings(read_config(tmp_path), "turn").tracks_in_turn


@pytest.mark.train_extra
@pytest.mark.parametrize("argv, message", [
    (["--tracks-in-turn"], "turn task only"),
    (["--task", "turn", "--mode", "direct", "--tracks-in-turn"], "residual mode only")])
def test_train_refuses_tracks_in_turn_on_propping_and_in_direct_mode(tmp_path, argv, message):
    from hma.train.__main__ import main

    with pytest.raises(SystemExit, match=message):
        main(["train", "--out", str(tmp_path / "run"), *argv, "--smoke"])


@pytest.mark.train_extra
def test_a_checkpoint_with_tracks_in_turn_keeps_it_through_a_resume(tmp_path):
    from hma.train.__main__ import main

    run, rollout = tmp_path / "run", ["--procs", "1", "--machines", "1"]
    main(["train", "--out", str(run), "--task", "turn", "--tracks-in-turn", "--steps", "400",
          "--batch", "80", *rollout])
    config = read_config(run / "checkpoint")
    assert config["tracks_in_turn"] and config_settings(config, "turn").tracks_in_turn
    main(["train", "--out", str(run), "--resume", "--steps", "800", *rollout])
    config = read_config(run / "checkpoint")
    assert config["timesteps"] == 800
    assert config["tracks_in_turn"] and config_settings(config, "turn").tracks_in_turn


def heading_error(scene):
    true = _wrap(_heading(scene._base_rot()[0]) - scene.heading0[0])
    return math.degrees(_wrap(scene.heading_est[0] - true))


def turn_with_and_without_the_fused_heading(rung, seed, after, base=None):
    base = base or TurnSettings()
    off = TurnScene(1, rung, settings=base)
    on = TurnScene(1, rung, settings=replace(base, fused_heading=True))
    seen = [(off.reset(0, seed)[None], on.reset(0, seed)[None])]
    gaps = []
    while off.k[0] * off.period < off.tasks[0].turn_span[1] + after:
        a, ra, da, _ = off.step(np.zeros((1, ACTIONS)))
        b, rb, db, _ = on.step(np.zeros((1, ACTIONS)))
        assert not da[0]
        assert np.array_equal(ra, rb) and np.array_equal(da, db)
        assert np.array_equal(off.data.qpos, on.data.qpos)
        seen.append((a, b))
        gaps.append(abs(heading_error(on) - heading_error(off)))
    for a, b in seen:
        assert set(np.flatnonzero(a[0] != b[0])) <= set(HEADING_TO_GO)
    assert not np.array_equal(seen[-1][0], seen[-1][1])
    return off, on, gaps


def test_the_fused_heading_changes_only_the_heading_to_go_and_is_closer_on_a_drawn_machine():
    off, on, _ = turn_with_and_without_the_fused_heading("machines", DRAWN_SEED, 0.0)
    assert abs(heading_error(on)) < 0.5 < 1.5 < abs(heading_error(off))


def test_the_fused_heading_agrees_with_the_integrated_one_with_no_sensor_noise():
    _, _, gaps = turn_with_and_without_the_fused_heading("nominal", SEED, 1.0)
    assert max(gaps) < 0.5 and gaps[-1] < 0.1


@pytest.mark.parametrize("seed, push", [(SEED, 0.5), (SEED, 1.0), (DEV_BASE + 2, 1.0)])
def test_the_fused_heading_does_not_take_a_swing_before_the_turn_as_gyro_bias(seed, push):
    scene = TurnScene(1, "nominal", settings=FUSED)
    scene.reset(0, seed)
    swing = np.zeros((1, ACTIONS))
    swing[0, 0] = push
    while scene.k[0] * scene.period < scene.tasks[0].turn_span[1]:
        k = int(scene.k[0])
        if k * scene.period <= scene.tasks[0].turn_span[0]:
            swung = math.degrees(abs(_wrap(scene.data.qpos[scene._swing_q[0]])))
        _, _, done, _ = scene.step(swing if 20 <= k < 30 else np.zeros((1, ACTIONS)))
        assert not done[0]
    assert swung > 1.0
    assert abs(heading_error(scene)) < 0.5


def test_the_fused_heading_is_refused_for_propping_and_read_from_config(tmp_path):
    with pytest.raises(ValueError, match="turning task only"):
        PropScene(1, "nominal", settings=replace(Settings(), fused_heading=True))
    with pytest.raises(ValueError, match="turning task only"):
        PropScene.bounds(replace(Settings(), fused_heading=True))
    for task in ({}, {"task": "prop"}):
        config = {"scale": 0.3, "mode": "residual", "fused_heading": True, **task}
        (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
        with pytest.raises(ValueError, match="turning task only"):
            read_config(tmp_path)
    for mode in ("residual", "direct"):
        config = {"task": "turn", "scale": 0.3, "mode": mode, "fused_heading": True}
        (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
        assert config_settings(read_config(tmp_path), "turn").fused_heading
    del config["fused_heading"]
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    assert not config_settings(read_config(tmp_path), "turn").fused_heading
    assert TurnScene(1, "nominal", settings=FUSED).obs_size == TurnScene(1, "nominal").obs_size


@pytest.mark.train_extra
def test_train_refuses_the_fused_heading_on_the_propping_task(tmp_path):
    from hma.train.__main__ import main

    with pytest.raises(SystemExit, match="turn task only"):
        main(["train", "--out", str(tmp_path / "run"), "--fused-heading", "--smoke"])


@pytest.mark.train_extra
def test_a_checkpoint_with_the_fused_heading_keeps_it_through_a_resume(tmp_path):
    from hma.train.__main__ import main

    run, rollout = tmp_path / "run", ["--procs", "1", "--machines", "1"]
    main(["train", "--out", str(run), "--task", "turn", "--fused-heading", "--steps", "400",
          "--batch", "80", *rollout])
    config = read_config(run / "checkpoint")
    assert config["fused_heading"] and config_settings(config, "turn").fused_heading
    main(["train", "--out", str(run), "--resume", "--steps", "800", *rollout])
    config = read_config(run / "checkpoint")
    assert config["timesteps"] == 800
    assert config["fused_heading"] and config_settings(config, "turn").fused_heading


@pytest.mark.train_extra
@pytest.mark.parametrize("option, gamma", [([], 0.97), (["--gamma", "0.99"], 0.99)])
def test_train_builds_ppo_with_the_discount_it_is_given_and_saves_it(tmp_path, option, gamma):
    from stable_baselines3 import PPO

    from hma.train.__main__ import main

    main(["train", "--out", str(tmp_path), *option, "--smoke"])
    config = json.loads((tmp_path / "checkpoint" / "config.json").read_text(encoding="utf-8"))
    assert config["gamma"] == gamma
    assert PPO.load(tmp_path / "checkpoint" / "model.zip", device="cpu").gamma == gamma


@pytest.mark.train_extra
@pytest.mark.parametrize("gamma", ["0", "1", "1.5", "-0.1"])
def test_train_refuses_a_discount_outside_zero_to_one(tmp_path, gamma):
    from hma.train.__main__ import main

    with pytest.raises(SystemExit, match="--gamma must lie between 0 and 1"):
        main(["train", "--out", str(tmp_path / "run"), "--gamma", gamma, "--smoke"])


@pytest.mark.train_extra
def test_a_resume_keeps_the_saved_discount_and_reads_a_checkpoint_without_one_as_097(tmp_path):
    from hma.train.__main__ import main

    path = tmp_path / "checkpoint" / "config.json"
    main(["train", "--out", str(tmp_path), "--smoke"])
    config = json.loads(path.read_text(encoding="utf-8"))
    del config["gamma"]
    path.write_text(json.dumps(config), encoding="utf-8")
    main(["train", "--out", str(tmp_path), "--resume", "--gamma", "0.99", "--smoke"])
    assert json.loads(path.read_text(encoding="utf-8"))["gamma"] == 0.97


CENTRED = replace(Settings(), centred_base=True)


def test_the_centred_base_sends_the_centred_controllers_commands_under_a_zero_residual():
    from hma.hydraulics import BaseController, CentredController
    from hma.train.scene import CONTROL_HZ
    from hma.train.task import PropPath

    plain, centred = PropScene(1, "machines"), PropScene(1, "machines", settings=CENTRED)
    plain.reset(0, SEED)
    centred.reset(0, SEED)
    assert type(plain.controllers[0]) is BaseController
    assert type(centred.controllers[0]) is CentredController
    scripted = CentredController(PropPath(centred.tasks[0], centred.pivot), CONTROL_HZ)
    nominal = BaseController(PropPath(centred.tasks[0], centred.pivot), CONTROL_HZ)
    differs, done = 0, False
    while not done:
        sensed = centred.layer.observe()
        t = centred.k[0] * centred.period
        expected = scripted(t, sensed.positions[0], sensed.pressures[0])
        differs += not np.allclose(expected, nominal(t, sensed.positions[0], sensed.pressures[0]))
        _, _, ended, _ = centred.step(np.zeros((1, VALVES)))
        assert np.array_equal(centred.sent[0], expected)
        done = bool(ended[0])
    assert differs > 10


def test_the_centred_base_is_refused_in_direct_mode_and_read_from_config_for_both_tasks(tmp_path):
    with pytest.raises(ValueError, match="residual mode only"):
        PropScene(1, "nominal", "direct", settings=CENTRED)
    with pytest.raises(ValueError, match="residual mode only"):
        TurnScene(1, "nominal", "direct", settings=CENTRED_TURN)
    for task in ({}, {"task": "turn"}):
        config = {"scale": 0.3, "mode": "direct", "centred_base": True, **task}
        (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
        with pytest.raises(ValueError, match="residual mode only"):
            read_config(tmp_path)
        config["mode"] = "residual"
        (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
        kind = task.get("task", "prop")
        assert config_settings(read_config(tmp_path), kind).centred_base
        del config["centred_base"]
        (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
        assert not config_settings(read_config(tmp_path), kind).centred_base
    centred = TurnScene(1, "nominal", settings=CENTRED_TURN)
    assert centred.obs_size == TurnScene(1, "nominal").obs_size


@pytest.mark.train_extra
@pytest.mark.parametrize("task", [[], ["--task", "turn"]])
def test_train_refuses_the_centred_base_in_direct_mode(tmp_path, task):
    from hma.train.__main__ import main

    with pytest.raises(SystemExit, match="residual mode only"):
        main(["train", "--out", str(tmp_path / "run"), *task, "--mode", "direct",
              "--centred-base", "--smoke"])


@pytest.mark.train_extra
@pytest.mark.parametrize("options, steps", [
    ([], 350), (["--task", "turn", "--tracks-in-turn", "--fused-heading"], 400)])
def test_a_checkpoint_with_the_centred_base_keeps_it_through_a_resume(tmp_path, options, steps):
    from hma.train.__main__ import main

    run, rollout = tmp_path / "run", ["--procs", "1", "--machines", "1"]
    main(["train", "--out", str(run), "--centred-base", *options, "--steps", str(steps),
          "--batch", str(steps // 5), *rollout])
    task = "turn" if options else "prop"
    config = read_config(run / "checkpoint")
    assert config["centred_base"] and config_settings(config, task).centred_base
    main(["train", "--out", str(run), "--resume", "--steps", str(2 * steps), *rollout])
    config = read_config(run / "checkpoint")
    assert config["timesteps"] == 2 * steps
    settings = config_settings(config, task)
    assert settings.centred_base
    assert settings.tracks_in_turn == settings.fused_heading == bool(options)


CENTRED_TURN = replace(TurnSettings(), centred_base=True)
RAMP_SEED = DEV_BASE + 2


def test_the_centred_turn_base_sends_the_scripted_commands_under_a_zero_residual():
    from hma.train.turn import START_STATE, SWING, CentredTurnController, TurnController

    seeds = (RAMP_SEED, SEED)
    scene = TurnScene(2, "machines", settings=CENTRED_TURN)
    for slot, seed in enumerate(seeds):
        scene.reset(slot, seed)
    assert all(type(c) is CentredTurnController for c in scene.controllers)
    scripted = [CentredTurnController(task, scene.pivot) for task in scene.tasks]
    nominal = [TurnController(task, scene.pivot) for task in scene.tasks]
    states = np.tile(START_STATE, (2, 1))
    history = np.zeros((2, 10))
    finding, differs, done = np.zeros(2, int), 0, False
    while not done:
        sensed, mean = scene.layer.observe(), scene.layer.observe_mean()
        if scene.k[0] == 0:
            history[:] = mean.positions[:, SWING, None]
        else:
            history = np.concatenate([history[:, 1:], mean.positions[:, SWING, None]], axis=1)
        t = scene.k[0] * scene.period
        expected = np.array([scripted[i](t, sensed.positions[i], sensed.pressures[i], history[i],
                                         mean.velocities[i, SWING], scene.heading_fused[i],
                                         states[i]) for i in range(2)])
        differs += sum(not np.allclose(expected[i], nominal[i](t, sensed.positions[i],
                                                               sensed.pressures[i]))
                       for i in range(2))
        _, _, ended, _ = scene.step(np.zeros((2, ACTIONS)))
        assert np.array_equal(scene.sent, expected)
        assert np.array_equal(scene.centred_state, states, equal_nan=True)
        finding += (states[:, 1] > 0) & (states[:, 4] == 0)
        done = bool(ended.any())
    assert t > max(task.recentre_span[0] for task in scene.tasks)
    assert finding[0] > 3 and differs > 100


def test_the_centred_turn_base_restores_mid_re_centring_bit_for_bit():
    scene = TurnScene(2, "machines", settings=CENTRED_TURN)
    scene.reset(0, RAMP_SEED)
    scene.reset(1, SEED)
    start = int(scene.tasks[0].recentre_span[0] / scene.period) + 3
    actions = np.random.default_rng(5).uniform(-0.05, 0.05, (start + 25, 2, ACTIONS))
    for action in actions[:start]:
        scene.step(action)
    assert scene.centred_state[0, 1] > 0 and scene.centred_state[0, 4] == 0
    saved = pickle.loads(pickle.dumps(scene.snapshot()))
    straight = [scene.step(action)[:3] for action in actions[start:]]
    other = TurnScene(2, "machines", settings=CENTRED_TURN)
    other.reset(0, 11)
    other.reset(1, 12)
    other.step(actions[0])
    other.restore(saved)
    replay = [other.step(action)[:3] for action in actions[start:]]
    assert all(np.array_equal(x, y) for a, b in zip(straight, replay, strict=True)
               for x, y in zip(a, b, strict=True))
    assert np.array_equal(scene.data.qpos, other.data.qpos)
    assert np.array_equal(scene.centred_state, other.centred_state, equal_nan=True)
    assert np.array_equal(scene.sent, other.sent)


def test_the_centred_turn_base_steers_by_the_fused_heading_whether_or_not_it_is_observed():
    off, on, _ = turn_with_and_without_the_fused_heading("machines", DRAWN_SEED, 1.0,
                                                         CENTRED_TURN)
    assert np.array_equal(off.heading_fused, on.heading_fused)
    assert np.array_equal(on.heading_est, on.heading_fused)
    assert not np.array_equal(off.heading_est, off.heading_fused)


def test_the_re_centring_ramps_the_swing_command_until_the_swing_moves():
    from hma.train import footing
    from hma.train.task import draw_turn_task
    from hma.train.turn import START_STATE, CentredTurnController

    task = draw_turn_task(SEED, TurnSettings(), footing.rear_pivot(), 0.1)
    controller = CentredTurnController(task, footing.rear_pivot())
    t0 = task.recentre_span[0]
    state = np.array(START_STATE)
    history = np.full(10, math.radians(2.0))
    ramp = [controller.recentre(t0 + 0.1 * k, history, 0.0, state) for k in range(5)]
    assert np.allclose(ramp, [-0.02 * k for k in range(5)]) and state[4] == 0
    controller.recentre(t0 + 0.5, history, 0.2, state)
    assert state[4] == 1 and state[5] == 0.0

    state = np.array(START_STATE)
    k = 0
    while state[4] == 0:
        controller.recentre(t0 + 0.1 * k, history, 0.0, state)
        k += 1
    assert k - 1 == 26 and state[5] == pytest.approx(0.2 * (2.6 - 1.2))

    state = np.array(START_STATE)
    assert controller.recentre(t0, np.full(10, math.radians(0.5)), 0.0, state) == 0.0
    assert state[4] == 1 and state[5] == 0.125


def test_pay_at_loss_is_refused_without_the_end_term_and_with_settle_pay(tmp_path):
    with pytest.raises(ValueError, match="needs the end term"):
        PropScene(1, "nominal", settings=replace(TO_GO, pay_at_loss=True))
    with pytest.raises(ValueError, match="only one of them"):
        PropScene(1, "nominal", settings=replace(LOSS, settle_pay=True))
    config = {"scale": 0.3, "smoothing": 0.28, "mode": "residual", "time_to_go": True,
              "end_term": False, "pay_at_loss": True}
    for changed, message in (({}, "pay at loss without the end term"),
                             ({"end_term": True, "settle_pay": True},
                              "both pay at loss and settle pay")):
        (tmp_path / "config.json").write_text(json.dumps({**config, **changed}),
                                              encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            read_config(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({**config, "end_term": True}),
                                          encoding="utf-8")
    assert config_settings(read_config(tmp_path)) == LOSS
    del config["pay_at_loss"]
    (tmp_path / "config.json").write_text(json.dumps({**config, "end_term": True}),
                                          encoding="utf-8")
    assert config_settings(read_config(tmp_path)) == END


@pytest.mark.train_extra
@pytest.mark.parametrize("options, message", [
    (["--time-to-go", "--pay-at-loss"], "--pay-at-loss needs --end-term"),
    (["--time-to-go", "--end-term", "--settle-pay", "--pay-at-loss"], "only one of them")])
def test_train_refuses_pay_at_loss_without_the_end_term_and_with_settle_pay(tmp_path, options,
                                                                            message):
    from hma.train.__main__ import main

    with pytest.raises(SystemExit, match=message):
        main(["train", "--out", str(tmp_path / "run"), *options, "--smoke"])


def test_pay_at_loss_gives_every_outcome_the_end_terms_total():
    kinds = set()
    for s, info in _outcomes():
        lost = (info["landing"] >= s.landing) + (info["hold_share"] < s.hold_share)
        paid = -LOSS.end_bonus * lost
        assert paid + end_reward(LOSS, info, paid) == pytest.approx(end_reward(END, info),
                                                                    abs=1e-12)
        assert end_reward(LOSS, info) == end_reward(END, info)
        early = end_reward(LOSS, {**info, "cause": "tilt"}, paid)
        assert early == -2 * LOSS.end_bonus - paid and early + paid == -2 * LOSS.end_bonus
        assert end_reward(LOSS, {**info, "cut_short": True}, paid) == 0.0
        kinds.add((info["passed"], lost))
    assert kinds == {(True, 0), (False, 0), (False, 1), (False, 2)}


def hold_lost(scene, i):
    total = hold_count(scene.tasks[i], scene.dt)
    missed = int(scene.hold_steps[i] - scene.in_band[i])
    return (total - missed) / total < scene.settings.hold_share


LOSS_SEEDS = {"passes": DEV_BASE + 8, "landing": DEV_BASE + 18, "hold": DEV_BASE + 4,
              "both": DEV_BASE + 1}


def test_pay_at_loss_pays_each_loss_when_it_becomes_certain_and_the_end_terms_total():
    seeds = list(LOSS_SEEDS.values())
    plain = PropScene(4, "machines", settings=END)
    moved = PropScene(4, "machines", settings=LOSS)
    for i, seed in enumerate(seeds):
        assert np.array_equal(plain.reset(i, seed), moved.reset(i, seed))
    lost = {i: {} for i in range(4)}
    gaps, totals, finished = [], np.zeros((2, 4)), {}
    while len(finished) < 4:
        a, ra, da, ia = plain.step(np.zeros((4, 4)))
        b, rb, db, ib = moved.step(np.zeros((4, 4)))
        assert np.array_equal(a, b) and np.array_equal(da, db)
        for i in set(range(4)) - set(finished):
            k = int(moved.k[i])
            totals[:, i] += ra[i], rb[i]
            for name, now in (("landing", moved.landing[i] >= Settings().landing),
                              ("hold", hold_lost(moved, i))):
                if now:
                    lost[i].setdefault(name, k)
            fresh = sum(at == k for at in lost[i].values())
            if da[i]:
                assert rb[i] - ra[i] == pytest.approx(END.end_bonus * (len(lost[i]) - fresh),
                                                      abs=1e-9)
                assert moved.hold_steps[i] == hold_count(moved.tasks[i], moved.dt)
                finished[i] = (ia[i], ib[i])
                plain.reset(i, seeds[i])
                moved.reset(i, seeds[i])
            elif fresh:
                assert rb[i] - ra[i] == pytest.approx(-END.end_bonus * fresh, abs=1e-9)
                gaps.append((i, k))
            else:
                assert ra[i] == rb[i]
    assert np.allclose(totals[0], totals[1], rtol=0.0, atol=1e-9)
    for i, name in enumerate(LOSS_SEEDS):
        before, after = finished[i]
        assert before["cause"] is None and after["end_term"] == pytest.approx(
            before["end_term"], abs=1e-12)
        failed = {"landing": not before["landing"] < Settings().landing,
                  "hold": not before["hold_share"] >= Settings().hold_share}
        assert {key for key, value in failed.items() if value} == set(lost[i])
        assert before["passed"] == (name == "passes")
        assert set(lost[i]) == ({"landing", "hold"} if name == "both"
                                else set() if name == "passes" else {name})
    assert len(gaps) == 4


def test_pay_at_loss_charges_an_early_end_both_losses_and_keeps_a_loss_through_a_cut():
    seeds = (DEV_BASE + 4, DEV_BASE)
    scene = PropScene(2, "machines", settings=LOSS)
    for i, seed in enumerate(seeds):
        scene.reset(i, seed)
    while (scene.settled == 0.0).any():
        _, reward, done, _ = scene.step(np.zeros((2, 4)))
        assert not done.any()
    assert all(hold_lost(scene, i) and scene.landing[i] < LOSS.landing for i in range(2))
    scene.data.xfrc_applied[scene.model.body(machine_prefix(0) + "bucket").id, 2] = 1e30
    _, reward, done, info = scene.step(np.zeros((2, 4)))
    assert done.all() and info[0]["cause"] == "unstable" and info[1]["cut_short"]
    assert np.array_equal(reward, [-LOSS.end_bonus, 0.0])
    assert [i["end_term"] for i in info] == [-2 * LOSS.end_bonus, -LOSS.end_bonus]

    scene.data.xfrc_applied[:] = 0.0
    for i, seed in enumerate(seeds):
        scene.reset(i, seed)
    for _ in range(2):
        scene.step(np.zeros((2, 4)))
    scene.data.xfrc_applied[scene.model.body(machine_prefix(1) + "bucket").id, 2] = 1e30
    _, reward, done, info = scene.step(np.zeros((2, 4)))
    assert done.all() and info[1]["cause"] == "unstable" and info[0]["cut_short"]
    assert np.array_equal(reward, [0.0, -2 * LOSS.end_bonus])
    assert [i["end_term"] for i in info] == [0.0, -2 * LOSS.end_bonus]


class Stopped(PropScene):
    causes = (*PropScene.causes, "stop")
    stop_at = -1

    def _ends(self):
        return {"stop": self.k == self.stop_at}


def test_pay_at_loss_charges_a_loss_that_becomes_certain_at_the_decision_of_an_early_end():
    seed = DEV_BASE + 4
    scene = PropScene(1, "machines", settings=LOSS)
    scene.reset(0, seed)
    while scene.settled[0] == 0.0:
        scene.step(np.zeros((1, 4)))
    lost_at = int(scene.k[0])
    for stop, paid in ((10, 0.0), (lost_at, 0.0), (lost_at + 1, -LOSS.end_bonus)):
        stopped = Stopped(1, "machines", settings=LOSS)
        stopped.stop_at = stop
        stopped.reset(0, seed)
        for _ in range(stop - 1):
            _, reward, done, _ = stopped.step(np.zeros((1, 4)))
            assert not done[0]
        assert stopped.settled[0] == paid
        certain = stopped.losses()[0].copy()
        _, reward, done, info = stopped.step(np.zeros((1, 4)))
        assert done[0] and info[0]["cause"] == "stop" and not info[0]["truncated"]
        assert stopped.losses()[0][1] == (stop >= lost_at) and certain[1] == (stop > lost_at)
        assert reward[0] == -2 * LOSS.end_bonus - paid
        assert info[0]["end_term"] == -2 * LOSS.end_bonus


@pytest.mark.train_extra
@pytest.mark.parametrize("options, settings", [
    (["--pay-at-loss"], LOSS), (["--gentle-lowering"], GENTLE),
    (["--pay-at-loss", "--gentle-lowering"], replace(LOSS, gentle_lowering=True))])
def test_a_checkpoint_with_pay_at_loss_or_gentle_lowering_keeps_it_through_a_resume(tmp_path,
                                                                                   options,
                                                                                   settings):
    from hma.train.__main__ import main

    run, rollout = tmp_path / "run", ["--procs", "1", "--machines", "1"]
    main(["train", "--out", str(run), "--time-to-go", "--end-term", *options, "--steps", "350",
          "--batch", "70", *rollout])
    assert config_settings(read_config(run / "checkpoint")) == settings
    main(["train", "--out", str(run), "--resume", "--steps", "700", *rollout])
    config = read_config(run / "checkpoint")
    assert config["timesteps"] == 700 and config_settings(config) == settings


def test_gentle_lowering_is_refused_without_the_end_term_and_read_from_config(tmp_path):
    with pytest.raises(ValueError, match="needs the end term"):
        PropScene(1, "nominal", settings=replace(TO_GO, gentle_lowering=True))
    config = {"scale": 0.3, "smoothing": 0.28, "mode": "residual", "time_to_go": True,
              "end_term": False, "gentle_lowering": True}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="gentle lowering without the end term"):
        read_config(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({**config, "end_term": True}),
                                          encoding="utf-8")
    assert config_settings(read_config(tmp_path)) == GENTLE
    del config["gentle_lowering"]
    (tmp_path / "config.json").write_text(json.dumps({**config, "end_term": True}),
                                          encoding="utf-8")
    assert config_settings(read_config(tmp_path)) == END


@pytest.mark.train_extra
def test_train_refuses_gentle_lowering_without_the_end_term(tmp_path):
    from hma.train.__main__ import main

    with pytest.raises(SystemExit, match="--gentle-lowering needs --end-term"):
        main(["train", "--out", str(tmp_path / "run"), "--time-to-go", "--gentle-lowering",
              "--smoke"])


def test_gentle_lowering_charges_only_tilt_below_the_reference_on_the_lowering():
    pitch = np.radians(np.linspace(-2.0, 12.0, 57))
    reference = math.radians(5.0)
    plain = np.abs(pitch - reference)
    below = pitch <= reference
    assert np.array_equal(gentle_error(pitch, reference, np.zeros(57, bool)), plain)
    lowering = gentle_error(pitch, reference, np.ones(57, bool))
    assert np.array_equal(lowering[below], plain[below])
    assert np.all(lowering[~below] == 0.0) and below.any() and not below.all()


def test_the_fast_lowering_charge_fires_only_near_the_ground_and_faster_than_allowed():
    s = GENTLE
    falls = np.radians(np.linspace(-10.0, 20.0, 121))
    for tilt in np.radians([-1.0, 0.0, 4.9, 5.0, 10.0]):
        for allowed in np.radians([0.0, 2.0, 3.5, 5.0]):
            extra = fast_lowering(s, falls, allowed, tilt)
            limit = max(math.radians(3.5), allowed)
            assert np.all(extra[falls <= limit] == 0.0)
            if tilt < math.radians(5.0):
                assert np.allclose(extra[falls > limit],
                                   s.sigma * (falls[falls > limit] - limit) / math.radians(2.5),
                                   rtol=1e-12, atol=0.0)
            else:
                assert np.all(extra == 0.0)
    landing = fast_lowering(s, math.radians(6.0), 0.0, 0.0)
    assert landing == pytest.approx(s.sigma, rel=1e-12)
    still = reward(s, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert still - reward(s, landing, 0.0, 0.0, 0.0, 0.0, 0.0) == pytest.approx(
        still - reward(s, math.radians(3.0), 0.0, 0.0, 0.0, 0.0, 0.0), rel=1e-12)
    worst = reward(s, fast_lowering(s, 100.0, 0.0, 0.0), 1.0, 1.0, 1.0, 1.0, 1.0)
    assert worst >= s.floor - sum(s.weights.values()) - 1e-12


def lowered(monkeypatch, settings, seed, kind=PropScene):
    import hma.train.scene as scene_module

    charged, real = [], scene_module.reward

    def capture(s, error, *rest):
        charged.append(float(np.asarray(error)[0]))
        return real(s, error, *rest)

    monkeypatch.setattr(scene_module, "reward", capture)
    scene = kind(1, "machines", settings=settings)
    observed, tilts, done = [scene.reset(0, seed)], [scene.tilt(0)], [False]
    while not done[0]:
        obs, _, done, info = scene.step(np.zeros((1, scene.actions)))
        observed.append(obs[0])
        tilts.append(scene.tilt(0))
    return np.array(charged), np.array(observed), np.array(tilts), info[0], scene


def test_gentle_lowering_forgives_lag_on_the_lowering_and_charges_a_fast_fall_near_the_ground(
        monkeypatch):
    seed = DEV_BASE + 18
    off, seen_off, tilts, scored_off, scene = lowered(monkeypatch, END, seed)
    on, seen_on, _, scored_on, _ = lowered(monkeypatch, GENTLE, seed)
    assert np.array_equal(seen_off, seen_on) and scored_off == scored_on
    start, end = scene.tasks[0].schedule[2:4]
    reference, pitch = tilts[:, 0], tilts[:, 1]
    falls, allowed = (pitch[:-1] - pitch[1:]) / 0.1, (reference[:-1] - reference[1:]) / 0.1
    near = pitch[1:] < math.radians(5.0)
    limit = np.maximum(allowed, math.radians(3.5))
    extra = np.where(near, GENTLE.sigma * np.maximum(falls - limit, 0.0) / math.radians(2.5), 0.0)
    k = np.arange(len(off))
    inside = (k * 0.1 >= start) & ((k + 1) * 0.1 < end)
    outside = ((k + 1) * 0.1 < start) | (k * 0.1 >= end)
    assert np.allclose(on[outside], off[outside] + extra[outside], rtol=0.0, atol=1e-9)
    assert np.array_equal(on[outside & (extra == 0.0)], off[outside & (extra == 0.0)])
    assert np.all(on[inside] <= off[inside] + extra[inside] + 1e-12)
    assert np.sum(inside & (on == 0.0) & (off > math.radians(2.0))) >= 50
    fired = extra > 1e-6
    assert fired.sum() >= 3 and np.all(near[fired]) and np.all(falls[fired] > limit[fired])
    assert scored_off["landing"] >= Settings().landing


def test_turning_time_to_go_counts_down_to_each_event_of_its_schedule():
    plain = TurnScene(1, "nominal", settings=replace(TurnSettings(), centred_base=True))
    timed = TurnScene(1, "nominal", settings=replace(TURN_TO_GO, centred_base=True))
    first = plain.reset(0, SEED), timed.reset(0, SEED)
    task = timed.tasks[0]
    start, end = task.turn_span
    assert task.schedule == (task.rest, task.rest + task.ramp_up, start, end,
                             end + task.ramp_down, *task.recentre_span, task.length)
    assert task.schedule[4] == pytest.approx(task.length - task.final)
    assert np.all(np.diff(task.schedule) > 0.0) and len(task.schedule) == TURN_EVENTS
    assert task.length <= TurnSettings().longest == pytest.approx(
        3.0 + 5.0 + 1.5 + 1.875 * 22.0 / 4.5 + 6.0 + 2.5 + 10.0 + 1.0)
    assert np.array_equal(first[0], first[1][:TURN_STACKED])
    assert np.array_equal(first[1][TURN_STACKED:], np.array(task.schedule) / TO_GO_SCALE)
    high = timed.bounds(timed.settings)[1][TURN_STACKED:]
    k, done = 0, False
    while not done:
        a, ra, da, ia = plain.step(np.zeros((1, ACTIONS)))
        b, rb, db, ib = timed.step(np.zeros((1, ACTIONS)))
        k, done = k + 1, bool(db[0])
        assert np.array_equal(a[0], b[0, :TURN_STACKED]) and np.array_equal(ra, rb)
        assert np.array_equal(da, db)
        assert np.allclose(b[0, TURN_STACKED:], expected_to_go(task, k), atol=1e-12)
        assert np.all(b[0, TURN_STACKED:] <= high)
    assert np.array_equal(b[0, TURN_STACKED:], np.zeros(TURN_EVENTS))
    assert ia[0] == ib[0] and ib[0]["truncated"] and "end_term" not in ib[0]


def turn_info(**changes):
    return {"cause": None, "hold_share": 1.0, "landing": 0.0, "bucket_down": False,
            "front_down": True, "front_carried": 1.0, "front_speed": 0.0, "heading": 0.2,
            "heading_error": 0.0, "belt_heading": 0.2, "turn_slide": 0.0, "peak_roll": 0.0,
            "stray_travel": 0.0, "stray_distance": 0.0, "swing_left": 0.0, **changes}


TURN_LOWEST_PASS = TURN_END.end_bonus + 2 * TURN_END.end_margin + 11 * TURN_END.end_margin / 2
TURN_BOUNDS = {"heading_error": math.radians(1.5), "turn_slide": 0.15,
               "peak_roll": math.radians(2.0), "belt_heading": math.radians(1.5),
               "stray_travel": 0.05, "stray_distance": 0.25, "swing_left": math.radians(2.0)}


def _turn_outcomes():
    s = TurnSettings()
    picks = {name: (0.0, bound, 2.5 * bound) for name, bound in TURN_BOUNDS.items()}
    props = ({}, {"landing": 0.3}, {"hold_share": 0.79, "front_carried": 0.5},
             {"bucket_down": True})
    for prop, values in itertools.product(props, itertools.product(*picks.values())):
        changes = dict(zip(picks, values, strict=True))
        changes["belt_heading"] = 0.2 - changes["belt_heading"]
        yield s, turn_info(**prop, **changes)


def test_the_turning_conditions_are_the_pass_mark_with_a_margin_each():
    s, kinds = TurnSettings(), set()
    passing, failing = [], []
    for _, info in _turn_outcomes():
        checks = turn_conditions(s, info)
        assert len(checks) == 14 and checks[:7] == conditions(s, info)
        turn = [abs(info["heading_error"]) > s.heading_band, info["turn_slide"] > s.turn_slide,
                info["peak_roll"] > s.peak_roll,
                abs(info["heading"] - info["belt_heading"]) > s.belts,
                info["stray_travel"] > s.stray_pass, info["stray_distance"] > s.distance_pass,
                abs(info["swing_left"]) > s.centred]
        assert [not ok for _, ok, _ in checks[7:]] == turn
        assert all(-1.0 <= margin <= 1.0 for _, _, margin in checks)
        assert all(margin >= 0.0 if ok else margin < 0.0 for _, ok, margin in checks[7:])
        passed = all(ok for _, ok, _ in checks)
        term = end_reward(TURN_END, info, listed=turn_conditions)
        expected = (TURN_END.end_bonus * passed + TURN_END.end_margin
                    * sum((1.0 + margin) / 2.0 for _, _, margin in checks[1:]))
        assert term == pytest.approx(expected, abs=1e-12)
        (passing if passed else failing).append(term)
        kinds.add((passed, sum(turn)))
    assert min(passing) > max(failing)
    assert min(passing) >= TURN_LOWEST_PASS == 35.0 and max(failing) <= 25.0
    assert {kind for _, kind in kinds} == set(range(8)) and (True, 0) in kinds


def test_no_turning_condition_moves_the_end_term_by_more_than_its_margin_weight():
    fail = {"landing": 1.0}
    for name, bound in TURN_BOUNDS.items():
        best, worst = (0.2, 0.2 + 10 * bound) if name == "belt_heading" else (0.0, 10 * bound)
        spread = (end_reward(TURN_END, turn_info(**fail, **{name: best}), listed=turn_conditions)
                  - end_reward(TURN_END, turn_info(**fail, **{name: worst}),
                               listed=turn_conditions))
        assert spread == pytest.approx(TURN_END.end_margin)
    clean = turn_info()
    assert end_reward(TURN_END, clean, listed=turn_conditions) == (
        TURN_END.end_bonus + 13 * TURN_END.end_margin)
    for ended in ({"cause": "stray"}, {"cut_short": True}):
        assert end_reward(TURN_END, {**clean, **ended}, listed=turn_conditions) == 0.0


TURN_SEEDS = {"passes": DEV_BASE, "landing": DEV_BASE + 5, "hold": DEV_BASE + 13,
              "both": DEV_BASE + 23, "re-centring": DEV_BASE + 31}


def test_the_turning_end_term_pays_the_pass_rules_conditions_once_at_the_scheduled_end():
    seeds = list(TURN_SEEDS.values())
    base = replace(TurnSettings(), centred_base=True)
    plain = TurnScene(5, "machines", settings=replace(base, time_to_go=True))
    paid = TurnScene(5, "machines", settings=replace(base, time_to_go=True, end_term=True))
    for i, seed in enumerate(seeds):
        assert np.array_equal(plain.reset(i, seed), paid.reset(i, seed))
    finished = {}
    while len(finished) < 5:
        a, ra, da, ia = plain.step(np.zeros((5, ACTIONS)))
        b, rb, db, ib = paid.step(np.zeros((5, ACTIONS)))
        assert np.array_equal(a, b) and np.array_equal(da, db)
        for i in set(range(5)) - set(finished):
            if da[i]:
                finished[i] = (ia[i], ib[i], rb[i] - ra[i], int(paid.k[i]))
                plain.reset(i, seeds[i])
                paid.reset(i, seeds[i])
            else:
                assert ra[i] == rb[i]
    for i, name in enumerate(TURN_SEEDS):
        scored, info, gap, k = finished[i]
        assert paid.tasks[i].length - 1e-9 <= k * paid.period < paid.tasks[i].length + 0.1
        assert scored["truncated"] and not info["truncated"] and info["cause"] is None
        assert {key: v for key, v in info.items() if key not in ("truncated", "end_term")} == {
            key: v for key, v in scored.items() if key != "truncated"}
        checks = turn_conditions(paid.settings, info)[1:]
        term = (END.end_bonus * info["passed"]
                + END.end_margin * sum((1.0 + margin) / 2.0 for _, _, margin in checks))
        assert info["end_term"] == pytest.approx(term, abs=1e-12)
        assert info["end_term"] == end_reward(paid.settings, info, listed=turn_conditions)
        assert gap == pytest.approx(term, abs=1e-4)
        assert (term >= TURN_LOWEST_PASS) == info["passed"] == (name == "passes")
        failed = {reason.split(" ")[0] for reason in paid.reasons(info)}
        assert failed == {"passes": set(), "landing": {"a"}, "hold": {"hold"},
                          "both": {"hold", "a", "heading", "upper"},
                          "re-centring": {"upper"}}[name]


def test_a_turning_early_end_and_a_cut_short_episode_earn_nothing_from_the_end_term():
    early = TurnScene(1, "nominal", "direct", settings=TURN_END)
    early.reset(0, SEED)
    drive, done = np.zeros((1, ACTIONS)), [False]
    drive[0, VALVES:] = 1.0
    while not done[0]:
        _, reward, done, info = early.step(drive)
    assert info[0]["cause"] == "stray" and reward[0] == 0.0 and info[0]["end_term"] == 0.0
    assert not info[0]["truncated"]

    scene = TurnScene(3, "nominal", settings=TURN_END)
    for i in range(3):
        scene.reset(i, SEED + i)
    for _ in range(2):
        scene.step(np.zeros((3, ACTIONS)))
    scene.data.xfrc_applied[scene.model.body(machine_prefix(1) + "bucket").id, 2] = 1e30
    _, reward, done, info = scene.step(np.zeros((3, ACTIONS)))
    assert done.all() and np.all(reward == 0.0)
    assert info[1]["cause"] == "unstable" and not info[1]["truncated"]
    for i in (0, 2):
        assert info[i]["cut_short"] and info[i]["truncated"]
    assert [i["end_term"] for i in info] == [0.0, 0.0, 0.0]


def test_the_turning_end_term_is_refused_without_time_to_go_and_read_from_config(tmp_path):
    with pytest.raises(ValueError, match="needs time to go"):
        TurnScene(1, "nominal", settings=replace(TurnSettings(), end_term=True))
    config = {"task": "turn", "scale": 0.3, "smoothing": 0.28, "mode": "residual",
              "time_to_go": False, "end_term": True}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="end term without time to go"):
        read_config(tmp_path)
    for timed, settings in (({"time_to_go": True}, TURN_END),
                            ({"time_to_go": True, "end_term": False}, TURN_TO_GO),
                            ({"end_term": False}, TurnSettings())):
        (tmp_path / "config.json").write_text(json.dumps({**config, **timed}), encoding="utf-8")
        assert config_settings(read_config(tmp_path), "turn") == settings


@pytest.mark.train_extra
def test_train_refuses_the_turning_end_term_without_time_to_go(tmp_path):
    from hma.train.__main__ import main

    with pytest.raises(SystemExit, match="--end-term needs --time-to-go"):
        main(["train", "--out", str(tmp_path / "run"), "--task", "turn", "--end-term", "--smoke"])


@pytest.mark.train_extra
@pytest.mark.parametrize("options, settings", [(
    ["--time-to-go", "--end-term", "--pay-at-loss", "--gentle-lowering", "--hold-heading",
     "--tracks-in-turn", "--fused-heading", "--centred-base"],
    replace(TURN_END, pay_at_loss=True, gentle_lowering=True, hold_heading=True,
            tracks_in_turn=True, fused_heading=True, centred_base=True))])
def test_a_turning_checkpoint_with_every_option_keeps_them_through_a_resume(tmp_path, options,
                                                                           settings):
    from hma.train.__main__ import main

    run, rollout = tmp_path / "run", ["--procs", "1", "--machines", "1"]
    main(["train", "--out", str(run), "--task", "turn", *options, "--steps", "400", "--batch",
          "80", *rollout])
    assert config_settings(read_config(run / "checkpoint"), "turn") == settings
    main(["train", "--out", str(run), "--resume", "--steps", "800", *rollout])
    config = read_config(run / "checkpoint")
    assert config["timesteps"] == 800 and config_settings(config, "turn") == settings
    header, *lines = list(csv.reader(open(run / "curve.csv", encoding="utf-8")))
    assert header[-1] == "mean_end_term"


TURN_ALL = replace(TurnSettings(), hold_heading=True, tracks_in_turn=True, fused_heading=True,
                   centred_base=True)
TURN_LOSS = replace(TURN_END, pay_at_loss=True)


def test_turning_pay_at_loss_pays_each_loss_when_it_becomes_certain_and_the_end_terms_total():
    seeds = list(TURN_SEEDS.values())
    timed = replace(TURN_ALL, time_to_go=True, end_term=True)
    plain = TurnScene(5, "machines", settings=timed)
    moved = TurnScene(5, "machines", settings=replace(timed, pay_at_loss=True))
    for i, seed in enumerate(seeds):
        assert np.array_equal(plain.reset(i, seed), moved.reset(i, seed))
    lost = {i: {} for i in range(5)}
    gaps, totals, finished = [], np.zeros((2, 5)), {}
    while len(finished) < 5:
        a, ra, da, ia = plain.step(np.zeros((5, ACTIONS)))
        b, rb, db, ib = moved.step(np.zeros((5, ACTIONS)))
        assert np.array_equal(a, b) and np.array_equal(da, db)
        for i in set(range(5)) - set(finished):
            k = int(moved.k[i])
            totals[:, i] += ra[i], rb[i]
            for name, now in (("landing", moved.landing[i] >= TurnSettings().landing),
                              ("hold", hold_lost(moved, i))):
                if now:
                    lost[i].setdefault(name, k)
            fresh = sum(at == k for at in lost[i].values())
            if da[i]:
                assert rb[i] - ra[i] == pytest.approx(END.end_bonus * (len(lost[i]) - fresh),
                                                      abs=1e-9)
                assert moved.hold_steps[i] == hold_count(moved.tasks[i], moved.dt)
                finished[i] = (ia[i], ib[i])
                plain.reset(i, seeds[i])
                moved.reset(i, seeds[i])
            elif fresh:
                assert rb[i] - ra[i] == pytest.approx(-END.end_bonus * fresh, abs=1e-9)
                gaps.append((i, k))
            else:
                assert ra[i] == rb[i]
    assert np.allclose(totals[0], totals[1], rtol=0.0, atol=1e-9)
    for i, name in enumerate(TURN_SEEDS):
        before, after = finished[i]
        assert before["cause"] is None and after["end_term"] == pytest.approx(
            before["end_term"], abs=1e-12)
        assert before["end_term"] == end_reward(plain.settings, before, listed=turn_conditions)
        assert set(lost[i]) == {"landing": {"landing"}, "hold": {"hold"},
                                "both": {"landing", "hold"}}.get(name, set())
    assert len(gaps) == 4


def test_turning_pay_at_loss_charges_an_early_end_every_unpaid_loss_and_keeps_one_through_a_cut():
    seeds = (DEV_BASE + 13, DEV_BASE + 16)
    scene = TurnScene(2, "machines", settings=replace(TURN_LOSS, centred_base=True))
    for i, seed in enumerate(seeds):
        scene.reset(i, seed)
    while (scene.settled == 0.0).any():
        _, _, done, _ = scene.step(np.zeros((2, ACTIONS)))
        assert not done.any()
    assert all(hold_lost(scene, i) and scene.landing[i] < TURN_LOSS.landing for i in range(2))
    scene.data.xfrc_applied[scene.model.body(machine_prefix(0) + "bucket").id, 2] = 1e30
    _, reward, done, info = scene.step(np.zeros((2, ACTIONS)))
    assert done.all() and info[0]["cause"] == "unstable" and info[1]["cut_short"]
    assert np.array_equal(reward, [-TURN_LOSS.end_bonus, 0.0])
    assert [i["end_term"] for i in info] == [-2 * TURN_LOSS.end_bonus, -TURN_LOSS.end_bonus]

    scene.data.xfrc_applied[:] = 0.0
    for i, seed in enumerate(seeds):
        scene.reset(i, seed)
    for _ in range(2):
        scene.step(np.zeros((2, ACTIONS)))
    scene.data.xfrc_applied[scene.model.body(machine_prefix(1) + "bucket").id, 2] = 1e30
    _, reward, done, info = scene.step(np.zeros((2, ACTIONS)))
    assert done.all() and info[1]["cause"] == "unstable" and info[0]["cut_short"]
    assert np.array_equal(reward, [0.0, -2 * TURN_LOSS.end_bonus])
    assert [i["end_term"] for i in info] == [0.0, -2 * TURN_LOSS.end_bonus]


class StoppedTurn(TurnScene):
    causes = (*TurnScene.causes, "stop")
    stop_at = -1

    def _ends(self):
        return {**super()._ends(), "stop": self.k == self.stop_at}


def test_turning_pay_at_loss_charges_a_loss_that_becomes_certain_at_an_early_end():
    seed, settings = DEV_BASE + 13, replace(TURN_LOSS, centred_base=True)
    scene = TurnScene(1, "machines", settings=settings)
    scene.reset(0, seed)
    while scene.settled[0] == 0.0:
        scene.step(np.zeros((1, ACTIONS)))
    lost_at = int(scene.k[0])
    stopped = StoppedTurn(1, "machines", settings=settings)
    stopped.stop_at = lost_at
    stopped.reset(0, seed)
    for _ in range(lost_at - 1):
        _, _, done, _ = stopped.step(np.zeros((1, ACTIONS)))
        assert not done[0]
    assert stopped.settled[0] == 0.0 and not stopped.losses()[0].any()
    _, reward, done, info = stopped.step(np.zeros((1, ACTIONS)))
    assert done[0] and info[0]["cause"] == "stop" and not info[0]["truncated"]
    assert stopped.losses()[0][1]
    assert reward[0] == -2 * settings.end_bonus and info[0]["end_term"] == -2 * settings.end_bonus


def test_turning_gentle_lowering_forgives_lag_on_the_lowering_and_charges_a_fast_fall(
        monkeypatch):
    base = replace(TURN_END, centred_base=True)
    off, seen_off, tilts, scored_off, scene = lowered(monkeypatch, base, TURN_SEEDS["landing"],
                                                      TurnScene)
    on, seen_on, _, scored_on, _ = lowered(monkeypatch, replace(base, gentle_lowering=True),
                                           TURN_SEEDS["landing"], TurnScene)
    assert np.array_equal(seen_off, seen_on) and scored_off == scored_on
    task = scene.tasks[0]
    start, end = task.lowering_span
    assert (start, end) == pytest.approx(task.schedule[3:5])
    reference, pitch = tilts[:, 0], tilts[:, 1]
    falls, allowed = (pitch[:-1] - pitch[1:]) / 0.1, (reference[:-1] - reference[1:]) / 0.1
    near = pitch[1:] < math.radians(5.0)
    limit = np.maximum(allowed, math.radians(3.5))
    extra = np.where(near, GENTLE.sigma * np.maximum(falls - limit, 0.0) / math.radians(2.5), 0.0)
    k = np.arange(len(off))
    inside = (k * 0.1 >= start) & ((k + 1) * 0.1 < end)
    outside = ((k + 1) * 0.1 < start) | (k * 0.1 >= end)
    assert np.allclose(on[outside], off[outside] + extra[outside], rtol=0.0, atol=1e-9)
    assert np.array_equal(on[outside & (extra == 0.0)], off[outside & (extra == 0.0)])
    assert np.all(on[inside] <= off[inside] + extra[inside] + 1e-12)
    assert np.sum(inside & (off - on > math.radians(1.0))) >= 15
    fired = extra > 1e-6
    assert fired.sum() >= 3 and np.all(near[fired]) and np.all(falls[fired] > limit[fired])
    assert scored_off["landing"] >= TurnSettings().landing


TOLD = replace(Settings(), told_base=True)
TOLD_TURN = replace(TurnSettings(), told_base=True)
TOLD_FIXTURE = Path(__file__).resolve().parents[1] / "mock" / "told"


def test_the_told_bases_give_the_commands_of_the_scripts_they_were_ported_from():
    from hma.hydraulics import ToldController
    from hma.train.scene import CONTROL_HZ
    from hma.train.task import PropPath
    from hma.train.turn import ToldTurnController

    recorded = json.loads((TOLD_FIXTURE / "prop.json").read_text(encoding="utf-8"))
    scene = PropScene(1, "machines")
    scene.reset(0, recorded["seed"])
    told = ToldController(PropPath(scene.tasks[0], scene.pivot), CONTROL_HZ, scene.machines[0])
    for row in recorded["states"]:
        command = told(row["t"], np.array(row["positions"]), np.array(row["pressures"]))
        np.testing.assert_allclose(command, row["command"], rtol=0.0, atol=1e-9)
    centring = 0
    for recorded in json.loads((TOLD_FIXTURE / "turn.json").read_text(encoding="utf-8")):
        scene = TurnScene(1, "machines")
        scene.reset(0, recorded["seed"])
        told = ToldTurnController(scene.tasks[0], scene.pivot, scene.machines[0],
                                  scene.track_band[0])
        for row in recorded["states"]:
            state = np.array(row["before"])
            command = told(row["t"], np.array(row["positions"]), np.array(row["pressures"]),
                           np.array(row["history"]), row["speed"], state)
            np.testing.assert_allclose(command, row["command"], rtol=0.0, atol=1e-9)
            np.testing.assert_allclose(state, row["after"], rtol=0.0, atol=1e-9)
            centring += state[1] > 0 and command[0] != 0.0
    assert centring > 20


def test_the_told_base_sends_the_told_controllers_commands_for_the_drawn_machine():
    from hma.hydraulics import BaseController, ToldController
    from hma.train.scene import CONTROL_HZ
    from hma.train.task import PropPath

    scene = PropScene(1, "machines", settings=TOLD)
    scene.reset(0, SEED)
    assert type(scene.controllers[0]) is ToldController
    assert scene.controllers[0].machine is scene.machines[0]
    path = PropPath(scene.tasks[0], scene.pivot)
    scripted = ToldController(path, CONTROL_HZ, scene.machines[0])
    nominal = BaseController(path, CONTROL_HZ)
    differs, done = 0, False
    while not done:
        sensed = scene.layer.observe()
        t = scene.k[0] * scene.period
        expected = scripted(t, sensed.positions[0], sensed.pressures[0])
        differs += not np.allclose(expected, nominal(t, sensed.positions[0], sensed.pressures[0]))
        _, _, ended, _ = scene.step(np.zeros((1, VALVES)))
        assert np.array_equal(scene.sent[0], expected)
        done = bool(ended[0])
    assert differs > 100


def test_the_told_turn_base_sends_its_commands_with_the_other_turning_options_on():
    from hma.train.turn import SWING, TOLD_START, ToldTurnController

    settings = replace(TURN_END, told_base=True, hold_heading=True, tracks_in_turn=True,
                       fused_heading=True, pay_at_loss=True, gentle_lowering=True)
    seeds = (RAMP_SEED, SEED)
    scene = TurnScene(2, "machines", settings=settings)
    for slot, seed in enumerate(seeds):
        scene.reset(slot, seed)
    assert all(type(c) is ToldTurnController for c in scene.controllers)
    assert all(c.machine is m for c, m in zip(scene.controllers, scene.machines, strict=True))
    assert np.array_equal([c.band for c in scene.controllers], scene.track_band)
    scripted = [ToldTurnController(task, scene.pivot, machine, band) for task, machine, band
                in zip(scene.tasks, scene.machines, scene.track_band, strict=True)]
    states = np.tile(TOLD_START, (2, 1))
    history = np.zeros((2, 10))
    done = False
    while not done:
        sensed, mean = scene.layer.observe(), scene.layer.observe_mean()
        if scene.k[0] == 0:
            history[:] = mean.positions[:, SWING, None]
        else:
            history = np.concatenate([history[:, 1:], mean.positions[:, SWING, None]], axis=1)
        t = scene.k[0] * scene.period
        expected = np.array([scripted[i](t, sensed.positions[i], sensed.pressures[i], history[i],
                                         mean.velocities[i, SWING], states[i]) for i in range(2)])
        _, _, ended, _ = scene.step(np.zeros((2, ACTIONS)))
        assert np.array_equal(scene.sent, expected)
        assert np.array_equal(scene.told_state, states, equal_nan=True)
        done = bool(ended.any())
    assert t > max(task.recentre_span[0] for task in scene.tasks)
    assert states[0, 1] > 0


def test_the_told_turn_base_restores_mid_re_centring_bit_for_bit():
    scene = TurnScene(2, "machines", settings=TOLD_TURN)
    scene.reset(0, RAMP_SEED)
    scene.reset(1, SEED)
    start = int(scene.tasks[0].recentre_span[0] / scene.period) + 3
    actions = np.random.default_rng(5).uniform(-0.05, 0.05, (start + 25, 2, ACTIONS))
    for action in actions[:start]:
        scene.step(action)
    assert scene.told_state[0, 1] > 0
    saved = pickle.loads(pickle.dumps(scene.snapshot()))
    straight = [scene.step(action)[:3] for action in actions[start:]]
    other = TurnScene(2, "machines", settings=TOLD_TURN)
    other.reset(0, 11)
    other.reset(1, 12)
    other.step(actions[0])
    other.restore(saved)
    replay = [other.step(action)[:3] for action in actions[start:]]
    assert all(np.array_equal(x, y) for a, b in zip(straight, replay, strict=True)
               for x, y in zip(a, b, strict=True))
    assert np.array_equal(scene.told_state, other.told_state, equal_nan=True)
    assert np.array_equal(scene.sent, other.sent)


def test_the_told_base_is_refused_in_direct_mode_or_with_the_centred_base_and_read_from_config(
        tmp_path):
    for scene, settings in ((PropScene, TOLD), (TurnScene, TOLD_TURN)):
        with pytest.raises(ValueError, match="residual mode only"):
            scene(1, "nominal", "direct", settings=settings)
        with pytest.raises(ValueError, match="only one"):
            scene(1, "nominal", settings=replace(settings, centred_base=True))
        assert scene(1, "nominal", settings=settings).obs_size == scene(1, "nominal").obs_size
    for task in ({}, {"task": "turn"}):
        kind = task.get("task", "prop")
        config = {"scale": 0.3, "mode": "direct", "told_base": True, **task}
        (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
        with pytest.raises(ValueError, match="residual mode only"):
            read_config(tmp_path)
        config.update(mode="residual", centred_base=True)
        (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
        with pytest.raises(ValueError, match="only one"):
            read_config(tmp_path)
        del config["centred_base"]
        (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
        assert config_settings(read_config(tmp_path), kind).told_base
        del config["told_base"]
        (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
        assert not config_settings(read_config(tmp_path), kind).told_base


@pytest.mark.train_extra
@pytest.mark.parametrize("task", [[], ["--task", "turn"]])
def test_train_refuses_the_told_base_in_direct_mode_or_with_the_centred_base(tmp_path, task):
    from hma.train.__main__ import main

    with pytest.raises(SystemExit, match="residual mode only"):
        main(["train", "--out", str(tmp_path / "run"), *task, "--mode", "direct",
              "--told-base", "--smoke"])
    with pytest.raises(SystemExit, match="only one"):
        main(["train", "--out", str(tmp_path / "run"), *task, "--told-base", "--centred-base",
              "--smoke"])


@pytest.mark.train_extra
@pytest.mark.parametrize("options, steps", [
    (["--time-to-go", "--end-term", "--pay-at-loss", "--gentle-lowering"], 350),
    (["--task", "turn", "--tracks-in-turn", "--fused-heading", "--hold-heading"], 400)])
def test_a_checkpoint_with_the_told_base_keeps_it_through_a_resume(tmp_path, options, steps):
    from hma.train.__main__ import main

    run, rollout = tmp_path / "run", ["--procs", "1", "--machines", "1"]
    main(["train", "--out", str(run), "--told-base", *options, "--steps", str(steps),
          "--batch", str(steps // 5), *rollout])
    task = "turn" if "turn" in options else "prop"
    config = read_config(run / "checkpoint")
    assert config["told_base"] and config_settings(config, task).told_base
    main(["train", "--out", str(run), "--resume", "--steps", str(2 * steps), *rollout])
    config = read_config(run / "checkpoint")
    assert config["timesteps"] == 2 * steps
    settings = config_settings(config, task)
    assert settings.told_base and not settings.centred_base
    assert settings.end_term == (task == "prop") and settings.hold_heading == (task == "turn")
