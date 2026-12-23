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
