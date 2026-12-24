import pytest

pytest.importorskip("gymnasium")

from hma.local_cycle import environment
from hma.local_cycle.gate import same_controller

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


def test_legacy_or_different_controller_cannot_supply_controls():
    config = dict(controller="abc", controller_schema=environment.CONTROLLER_SCHEMA)
    assert same_controller(dict(config), config)
    assert not same_controller(dict(controller="abc"), config)
    assert not same_controller(dict(config, controller="xyz"), config)
    assert not same_controller(dict(config, controller_schema="raw-v1"), config)
