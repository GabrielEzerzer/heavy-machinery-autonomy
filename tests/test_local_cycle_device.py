"""Physics selection and replay checks without a renderer or a device."""

from types import SimpleNamespace

import pytest

pytest.importorskip("gymnasium")

from hma.local_cycle import environment, gate
from hma.local_cycle.environment import Cycle, digest, matches_trace, write

pytestmark = pytest.mark.train_extra


def reference(device):
    return dict(device=device, versions=["example==1"], revision="abc", source_sha256="a" * 64)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_same_world_settings_and_trace_binding(monkeypatch, device):
    monkeypatch.setattr(environment, "Trials", SimpleNamespace)
    monkeypatch.setattr(gate, "provenance", reference)
    world = Cycle(physics_device=device).world
    default = vars(Cycle().world)
    assert default["device"] == "cpu"
    assert vars(world) == dict(default, device=device)
    ref = reference(device)
    assert dict(gate.identity(device)["reference"], revision="abc") == ref
    assert matches_trace(ref, dict(ref), device)
    for key in ref:
        assert not matches_trace(ref, dict(ref) | {key: "changed"}, device)
    other = "cpu" if device == "cuda:0" else "cuda:0"
    assert not matches_trace(ref, dict(ref), other)
    with pytest.raises(ValueError, match="Unsupported"):
        Cycle(physics_device="auto")


def test_gate_rejects_mismatched_recorded_device(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "provenance", reference)
    config = gate.identity("cuda:0")
    path = tmp_path / "0-demonstrator"
    path.mkdir()
    write(path / "result.json", dict(
        config | dict(reference=reference("cuda:0")), status="terminated",
        case=dict(gate.CASES[0], id="demonstrator"), dx=0.1, hz=256, ideal=False, sha256={},
    ))
    write(path / "evaluation.json", dict(
        valid=True, receipt_sha256=digest(path / "result.json"),
        replay=dict(reference("cpu"), model_sha256=config["model"]),
    ))
    with pytest.raises(ValueError, match="Unverified control"):
        gate.verify_controls(tmp_path, physics_device="cuda:0")
