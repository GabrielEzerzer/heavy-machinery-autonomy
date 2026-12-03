import csv
import json
from dataclasses import replace

import numpy as np
import pytest

from hma.hydraulics import NOMINAL, draw_machine
from hma.hydraulics.params import EFFECTS, GROUPS
from hma.machine import machine_prefix
from hma.train.evaluate import read_config
from hma.train.privileged import BLOCK, PARTS, machine_block
from hma.train.scene import EVENTS, HISTORY, PropScene
from hma.train.task import DEV_BASE, Settings, TurnSettings
from hma.train.turn import TurnScene

SEED = DEV_BASE + 3
STACKED = HISTORY * PropScene.frame
ALL = replace(Settings(), time_to_go=True, end_term=True, privileged=True)
TIMED = replace(Settings(), time_to_go=True, end_term=True)


def test_the_block_holds_the_four_response_times_zero_for_the_nominal_machine():
    assert PARTS == ("delay", "lag", "deadband", "sensor_latency") and BLOCK == 13
    assert np.array_equal(machine_block(NOMINAL), np.zeros(BLOCK))
    blocks = np.array([machine_block(draw_machine(seed)) for seed in range(300)])
    assert np.all(np.abs(blocks) <= 1.0)
    assert np.all(np.ptp(blocks, axis=0) > 0.1)
    timing = {"delay", "valve", "sensors"}
    rest = tuple(effect for effect in EFFECTS if effect not in timing)
    assert np.array_equal(machine_block(draw_machine(7, rest)), np.zeros(BLOCK))
    assert not set(PARTS) & {name for effect in rest for name in GROUPS[effect]}
    for name, where in (("delay", slice(0, 4)), ("lag", slice(4, 8)),
                        ("deadband", slice(8, 12)), ("sensor_latency", slice(12, 13))):
        moved = replace(NOMINAL, **{name: getattr(draw_machine(5), name)})
        block = machine_block(moved)
        assert np.all(block[where] != 0.0) and np.count_nonzero(block) == where.stop - where.start


def test_the_block_follows_each_slot_after_the_frames_and_time_to_go_and_changes_nothing_else():
    known, timed, plain = (PropScene(2, "machines", settings=s) for s in (ALL, TIMED, None))
    alone = PropScene(2, "machines", settings=replace(Settings(), privileged=True))
    assert known.obs_size == STACKED + EVENTS + BLOCK == len(PropScene.bounds(ALL)[0])
    assert alone.obs_size == STACKED + BLOCK and plain.obs_size == STACKED
    for slot in range(2):
        obs = [scene.reset(slot, SEED + slot) for scene in (known, timed, plain, alone)]
        assert np.array_equal(obs[0][:-BLOCK], obs[1])
        assert np.array_equal(obs[0][-BLOCK:], machine_block(draw_machine(SEED + slot)))
        assert np.array_equal(obs[2], obs[1][:STACKED])
        assert np.array_equal(obs[3], np.concatenate([obs[2], obs[0][-BLOCK:]]))
    for _ in range(20):
        steps = [scene.step(np.full((2, 4), 0.1)) for scene in (known, timed, plain, alone)]
        assert np.array_equal(steps[0][0][:, :-BLOCK], steps[1][0])
        assert np.array_equal(steps[2][0], steps[1][0][:, :STACKED])
        assert np.array_equal(steps[3][0][:, :STACKED], steps[2][0])
        assert np.array_equal(steps[0][1], steps[1][1])
    for slot in range(2):
        assert np.array_equal(steps[0][0][slot, -BLOCK:], machine_block(draw_machine(SEED + slot)))
    obs = known.reset(0, SEED + 9)
    assert np.array_equal(obs[-BLOCK:], machine_block(draw_machine(SEED + 9)))
    saved = known.snapshot()
    other = PropScene(2, "machines", settings=ALL)
    other.reset(0, SEED + 20)
    other.reset(1, SEED + 21)
    other.restore(saved)
    assert np.array_equal(other.observation(0)[-BLOCK:], obs[-BLOCK:])


@pytest.mark.train_extra
def test_a_failure_hands_back_the_block_of_the_machine_that_was_running_not_the_next():
    from hma.train.vec import SceneVecEnv

    seeds = [SEED + k for k in range(6)]
    env = SceneVecEnv(3, "machines", "residual", 0, ALL, seeds=seeds)
    env.reset()
    for _ in range(2):
        env.step_async(np.zeros((3, 4)))
        before = env.step_wait()[0]
    env.scene.data.xfrc_applied[env.scene.model.body(machine_prefix(1) + "bucket").id, 2] = 1e30
    env.step_async(np.zeros((3, 4)))
    obs, _, done, infos = env.step_wait()
    assert done.all() and infos[1]["cause"] == "unstable"
    assert infos[0]["cut_short"] and infos[2]["cut_short"]
    for i in range(3):
        last = infos[i]["terminal_observation"]
        assert np.array_equal(last, before[i])
        assert np.array_equal(last[-BLOCK:],
                              machine_block(draw_machine(seeds[i])).astype(np.float32))
        assert np.array_equal(obs[i, -BLOCK:],
                              machine_block(draw_machine(seeds[3 + i])).astype(np.float32))
        assert not np.array_equal(last[-BLOCK:], obs[i, -BLOCK:])


@pytest.mark.train_extra
def test_the_turning_task_refuses_the_machine_block_in_all_four_places(tmp_path):
    from hma.train.__main__ import main
    from hma.train.vec import spaces_for

    settings = replace(TurnSettings(), privileged=True)
    with pytest.raises(ValueError, match="propping task only"):
        TurnScene(1, "nominal", settings=settings)
    with pytest.raises(ValueError, match="propping task only"):
        spaces_for("turn", settings)
    config = {"task": "turn", "scale": 0.3, "mode": "residual", "privileged": True}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="machine block for the turn task"):
        read_config(tmp_path)
    with pytest.raises(SystemExit, match="--privileged are built for the prop task only"):
        main(["train", "--out", str(tmp_path / "run"), "--task", "turn", "--privileged",
              "--smoke"])


@pytest.mark.train_extra
def test_a_checkpoint_with_all_three_options_trains_scores_plays_and_resumes(tmp_path):
    from stable_baselines3.common.save_util import load_from_zip_file

    from hma.train.__main__ import main
    from hma.train.evaluate import config_settings, load_policy
    from hma.train.play import checkpoint_config, episodes

    run, rollout = tmp_path / "run", ["--procs", "1", "--machines", "1", "--rung", "machines"]
    main(["train", "--out", str(run), "--privileged", "--time-to-go", "--end-term",
          "--steps", "350", "--batch", "70", *rollout])
    checkpoint = run / "checkpoint"
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    assert config["privileged"] and config["time_to_go"] and config["end_term"]
    data, _, _ = load_from_zip_file(checkpoint / "model.zip", device="cpu")
    assert data["observation_space"].shape == (STACKED + EVENTS + BLOCK,)
    assert np.array_equal(data["observation_space"].high[-BLOCK:], np.ones(BLOCK, np.float32))

    main(["score", "--out", str(tmp_path / "score"), "--checkpoint", str(checkpoint),
          "--dev-size", "1", *rollout])
    rows = list(csv.DictReader(open(tmp_path / "score" / "score_machines.csv", encoding="utf-8")))
    assert len(rows) == 2 and rows[0]["controller"] != rows[1]["controller"]

    loaded = checkpoint_config(str(checkpoint), "prop")
    assert config_settings(loaded).privileged
    steps = episodes("machines", DEV_BASE, load_policy(checkpoint), loaded["mode"],
                     config_settings(loaded))
    scenes, _ = next(steps)
    assert scenes[1].obs_size == STACKED + EVENTS + BLOCK and scenes[0].obs_size == STACKED
    for _ in range(3):
        next(steps)

    main(["train", "--out", str(run), "--resume", "--steps", "700", *rollout])
    resumed = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    assert resumed["privileged"] and resumed["timesteps"] == 700
    _, *lines = list(csv.reader(open(run / "curve.csv", encoding="utf-8")))
    assert [int(line[0]) for line in lines] == [350, 700]
