import json

import numpy as np
import pytest


@pytest.mark.train_extra
def test_reach_update(tmp_path):
    pytest.importorskip("stable_baselines3")
    from hma.extraction.train import train

    path = tmp_path / "pilot"
    train(path, 1, 120)
    run = json.loads((path / "run.json").read_text())
    assert run["status"] == "complete"
    assert [row["steps"] for row in run["checkpoints"]] == [0, 64]
    events = list(map(json.loads, (path / "events.jsonl").read_text().splitlines()))
    moves = [row for row in events if row["event"] == "move"]
    assert len(moves) == 64
    commands = np.array([m["command"] for m in moves])
    assert not commands[:, [0, 4, 5]].any()
    assert np.ptp(commands[:, 1:4], axis=0).min() > 0
    assert len({m["case"] for m in moves}) == 2
    assert all(m["source_s"] == (m["tick"] - 1) / 32 for m in moves)
    assert events[-1]["losses"]["train/n_updates"] == 4


@pytest.mark.train_extra
def test_crash_retains_faulting_attempt(tmp_path, monkeypatch):
    from hma.extraction.train import train
    from hma.world.trials import Trials, read_inputs

    def crash(self):
        raise RuntimeError("controlled fault")

    monkeypatch.setattr(Trials, "_step", crash)
    path = tmp_path / "fault"
    with pytest.raises(RuntimeError, match="controlled fault"):
        train(path, 1, 120)
    run = json.loads((path / "run.json").read_text())
    assert run["status"] == "stopped"
    assert len(run["checkpoints"]) == 1
    log = list(map(json.loads, (path / "events.jsonl").read_text().splitlines()))
    assert log[-1]["event"] == "stopped"
    _, _, commands, _ = read_inputs(next(path.glob("stopped-*.npz")))
    assert len(commands) == 1


@pytest.mark.train_extra
def test_reproducible_update_boundary(tmp_path):
    import torch
    from stable_baselines3 import PPO

    from hma.extraction.train import train

    fresh, resumed = tmp_path / "fresh", tmp_path / "resumed"
    train(fresh, 2, 180)
    train(resumed, 1, 120, resume=fresh / "step-64.zip")
    events = (resumed / "events.jsonl").read_bytes()
    assert events and (fresh / "events.jsonl").read_bytes().endswith(events)

    def params(path):
        return PPO.load(path / "step-128.zip", device="cpu").get_parameters()

    def identical(a, b):
        if isinstance(a, dict):
            assert a.keys() == b.keys()
            for k in a:
                identical(a[k], b[k])
        elif isinstance(a, torch.Tensor):
            assert torch.equal(a, b)
        else:
            assert a == b

    identical(params(fresh), params(resumed))
    with pytest.raises(ValueError, match="Incompatible"):
        train(tmp_path / "mismatch", 1, 120, seed=5, resume=fresh / "step-64.zip")
