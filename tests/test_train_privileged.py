import numpy as np
import pytest

from hma.hydraulics import NOMINAL, draw_machine
from hma.hydraulics.params import EFFECTS
from hma.train.privileged import BLOCK, machine_block
from hma.train.scene import FRAME, HISTORY, PropScene
from hma.train.task import DEV_BASE

SEEDS = (DEV_BASE + 3, DEV_BASE + 30)
LATER = DEV_BASE + 41


def test_the_nominal_machine_reads_zero_and_every_entry_varies_within_one():
    assert np.array_equal(machine_block(NOMINAL), np.zeros(BLOCK))
    blocks = np.array([machine_block(draw_machine(seed)) for seed in range(300)])
    assert np.all(np.abs(blocks) <= 1.0)
    assert np.all(np.ptp(blocks, axis=0) > 0.1)
    for effect in EFFECTS:
        assert np.any(machine_block(draw_machine(7, (effect,))) != 0.0), effect


def test_the_block_describes_the_machine_simulated_in_each_slot_after_every_reset():
    known, plain = PropScene(2, "machines", privileged=True), PropScene(2, "machines")
    for slot, seed in enumerate(SEEDS):
        obs = known.reset(slot, seed)
        assert obs.shape == (HISTORY * FRAME + BLOCK,)
        assert np.array_equal(obs[:-BLOCK], plain.reset(slot, seed))
        assert np.array_equal(obs[-BLOCK:], machine_block(known.layer.machines[slot]))
        assert np.array_equal(obs[-BLOCK:], machine_block(draw_machine(seed)))
    for _ in range(3):
        obs, *_ = known.step(np.zeros((2, 4)))
        assert np.array_equal(obs[:, :-BLOCK], plain.step(np.zeros((2, 4)))[0])
    for slot in range(2):
        assert np.array_equal(obs[slot, -BLOCK:], machine_block(known.layer.machines[slot]))
    obs = known.reset(0, LATER)
    assert np.array_equal(obs[-BLOCK:], machine_block(draw_machine(LATER)))
    assert not np.array_equal(obs[-BLOCK:], machine_block(draw_machine(SEEDS[0])))
    obs, *_ = known.step(np.zeros((2, 4)))
    assert np.array_equal(obs[0, -BLOCK:], machine_block(known.layer.machines[0]))
    assert np.array_equal(obs[1, -BLOCK:], machine_block(draw_machine(SEEDS[1])))


@pytest.mark.train_extra
def test_a_restored_checkpoint_observes_the_machines_it_saved(tmp_path):
    from stable_baselines3.common.vec_env import VecNormalize

    from hma.train.__main__ import EGLI_HUTTER, build_model, load_checkpoint, save_checkpoint
    from hma.train.vec import SceneVecEnv

    env = SceneVecEnv(2, "machines", "residual", 0, privileged=True)
    venv = VecNormalize(env, norm_obs=True, norm_reward=False, gamma=EGLI_HUTTER["gamma"])
    model = build_model(venv, 8, 0, 0.3)
    model._last_obs = venv.reset()
    model._last_obs = venv.step(np.zeros((2, 4)))[0]
    model._last_episode_starts = np.zeros(2, bool)
    saved = env.observations()
    save_checkpoint(tmp_path / "checkpoint", model, venv, env, {"privileged": True})

    other = SceneVecEnv(2, "machines", "residual", 7, privileged=True)
    other.reset()
    assert not np.array_equal(other.observations()[:, -BLOCK:], saved[:, -BLOCK:])
    resumed, rvenv, config = load_checkpoint(tmp_path / "checkpoint", other)
    assert config["privileged"]
    restored = other.observations()
    assert np.array_equal(restored, saved)
    for slot in range(2):
        assert np.array_equal(restored[slot, -BLOCK:],
                              machine_block(other.scene.layer.machines[slot]).astype(np.float32))
    assert np.array_equal(rvenv.old_obs, saved)


def test_score_and_play_run_a_privileged_checkpoint_with_the_block(tmp_path, monkeypatch):
    import json
    from argparse import Namespace

    from hma.train import evaluate, play
    from hma.train.__main__ import score

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    config = checkpoint / "config.json"
    config.write_text(json.dumps({"mode": "residual", "scale": 0.3, "privileged": True}),
                      encoding="utf-8")
    seen = []

    def fake_score(rung, mode, seeds, machines, procs, path, settings=None, task="prop",
                   held_out=False, privileged=False):
        seen.append((path is not None, privileged))
        return []

    def fake_watch(rung, seed, policy=None, mode="residual", settings=None, task=None,
                   kind="prop", briefing=None, privileged=False):
        seen.append(("play", privileged))
        return []

    monkeypatch.setattr(evaluate, "score", fake_score)
    monkeypatch.setattr(evaluate, "write", lambda rows, out, name, note="": config)
    monkeypatch.setattr(evaluate, "load_policy", lambda path: None)
    monkeypatch.setattr(play, "watch", fake_watch)
    score(Namespace(checkpoint=str(checkpoint), task=None, rung="machines",
                    out=str(tmp_path / "out"), dev_size=1, held_out=None, machines=1, procs=1))
    play.watch_checkpoint("machines", DEV_BASE, str(checkpoint))
    assert seen == [(False, False), (True, True), ("play", True)]
