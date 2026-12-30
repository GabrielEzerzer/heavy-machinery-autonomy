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
