import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gymnasium")

from hma.local_cycle import environment
from hma.local_cycle.controls import CASES, CONTROLS, demonstration
from hma.local_cycle.driver import task
from hma.local_cycle.gate import follows_script, identity, same_source
from hma.world.scenario import Scenario

pytestmark = pytest.mark.train_extra


def test_controller_line_endings(tmp_path, monkeypatch):
    source = tmp_path / "local_cycle" / "driver.py"
    source.parent.mkdir()
    extraction = tmp_path / "extraction" / "skill.py"
    extraction.parent.mkdir()
    monkeypatch.setattr(environment, "__file__", str(source.parent / "environment.py"))
    source.write_bytes(b"speed = 1\n")
    extraction.write_bytes(b"height = 2\r\n")
    expected = environment.controller_digest()
    raw = environment.controller_digest(raw=True)
    source.write_bytes(b"speed = 1\r\n")
    extraction.write_bytes(b"height = 2\n")
    assert environment.controller_digest() == expected
    assert environment.controller_digest(raw=True) != raw
    extraction.write_bytes(b"height = 3\n")
    assert environment.controller_digest() != expected


def test_controls_outlive_a_commit_but_not_a_changed_source_or_machine():
    config = identity()
    assert "revision" not in config["reference"]
    row = dict(config, reference=dict(config["reference"], revision="an earlier commit"))
    audit = dict(replay=dict(model_sha256=config["model"]))
    assert same_source(row, audit, config)
    assert not same_source(dict(row, controller="xyz"), audit, config)
    assert not same_source(dict(row, controller_schema="raw-v1"), audit, config)
    assert not same_source(row, dict(replay=dict(model_sha256="another mesh")), config)
    for key in config["reference"]:
        changed = dict(row, reference=dict(row["reference"], **{key: "changed"}))
        assert not same_source(changed, audit, config)
        assert not same_source(dict(row, reference={}), audit, config)


def test_each_control_must_follow_its_own_script():
    case = CASES[0]
    patch, _ = task(Scenario(case["site"]).specification(), case["practice"])

    def moves(name, count=None):
        return [dict(command=[*row, 0, 0]) for row in demonstration(patch, name)[:count]]

    for recorded in CONTROLS:
        assert [n for n in CONTROLS if follows_script(n, patch, moves(recorded))] == [recorded]
    assert follows_script("overcut", patch, moves("overcut", 306))
    assert not follows_script("overcut", patch, moves("overcut", 150))


def test_a_run_continues_past_a_simulator_fault(tmp_path, monkeypatch):
    pytest.importorskip("stable_baselines3")
    import gymnasium as gym

    from hma.local_cycle import pilot

    class Stub(gym.Env):
        observation_space = gym.spaces.Box(-1, 1, (3,), np.float32)
        action_space = gym.spaces.Box(-1, 1, (4,), np.float32)
        path = first = None
        moves = ()
        total = trial_s = map_s = 0.0

        def __init__(self, deadline, physics_device):
            pass

        def reset(self, *, seed=None, options=None):
            self.case, self.left = next(self.cases), 64
            Path(self.path).mkdir()
            (Path(self.path) / "result.json").write_text("{}")
            return np.zeros(3, np.float32), {}

        def step(self, action):
            if self.case["id"] == "practice-1":
                raise RuntimeError("Hydraulic energy discrepancy exceeds 2%")
            self.left -= 1
            info = dict(reason="supported")
            return np.zeros(3, np.float32), 1.0, not self.left, False, info

        def stop(self, reason):
            pass

        def check_time(self):
            pass

    monkeypatch.setattr(pilot, "Cycle", Stub)
    monkeypatch.setattr(pilot, "identity", lambda device: "same")
    monkeypatch.setattr(pilot, "verify_controls", lambda root, physics_device: {})
    (tmp_path / "controls.json").write_text("{}")
    with pytest.raises(RuntimeError, match="Hydraulic"):
        pilot.train(tmp_path / "a", tmp_path, 900, 3)
    old = pilot.read(tmp_path / "a" / "run.json")
    assert old["status"] == "stopped" and old["next"] == 2 and old["charged_s"] < 900
    assert "Hydraulic" in old["attempts"][-1]["stopped"]
    assert [c["block"] for c in old["checkpoints"]] == [0, 1]
    first = tmp_path / "a" / "block-0.zip"
    with pytest.raises(ValueError, match="Incompatible"):
        pilot.train(tmp_path / "b", tmp_path, 900, 1, resume=first)
    pilot.train(tmp_path / "c", tmp_path, 1200, 1, resume=tmp_path / "a" / "block-1.zip")
    new = pilot.read(tmp_path / "c" / "run.json")
    assert [a["case"]["id"] for a in new["attempts"]] == ["practice-2"]
    assert new["status"] == "complete" and new["next"] == 3
    assert [c["decisions"] for c in new["checkpoints"]] == [64, 128]
    pilot.train(tmp_path / "d", tmp_path, 1200, 1, resume=tmp_path / "c" / "block-3.zip")
    seen, load = [], pilot.PPO.load
    monkeypatch.setattr(
        pilot.PPO, "load", lambda file, **kw: seen.append(Path(file)) or load(file, **kw))
    pilot.compare(tmp_path / "pair", tmp_path / "d", 0, 60)
    assert [f.resolve() for f in seen] == [
        tmp_path / "a" / "block-0.zip", tmp_path / "d" / "block-4.zip"]
    changed = dict(old, config=dict(old["config"], seed=18))
    (tmp_path / "a" / "run.json").write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="changed parent"):
        pilot.compare(tmp_path / "other", tmp_path / "d", 0, 60)
    report = dict(new, parent=dict(new["parent"], report=pilot.digest(tmp_path / "a" / "run.json")))
    with pytest.raises(ValueError, match="Settings changed"):
        pilot.origin(tmp_path / "c", report)
