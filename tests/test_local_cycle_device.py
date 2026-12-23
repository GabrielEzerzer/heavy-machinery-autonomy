"""Physics selection and replay checks without a renderer or a device."""

import json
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


def test_restore_and_compare_refuse_other_physics_before_opening_world(tmp_path, monkeypatch):
    pytest.importorskip("stable_baselines3")
    from hma.local_cycle import pilot

    monkeypatch.setattr(gate, "provenance", reference)
    monkeypatch.setattr(pilot, "Cycle", lambda **kw: pytest.fail("opened world"))
    controls = tmp_path / "controls.json"
    cuda = dict(config=gate.identity("cuda:0"), receipts={})
    write(controls, cuda)

    def verify(path, *, physics_device):
        assert physics_device == "cuda:0"
        return cuda

    monkeypatch.setattr(pilot, "verify_controls", verify)
    old = dict(
        identity=gate.identity(), controls=digest(controls), seed=17, ppo=pilot.PPO_SETTINGS,
        matched=pilot.MATCHED, learner="cpu",
    )
    block = tmp_path / "block-1.zip"
    block.write_bytes(b"fixture")
    run = dict(config=old, status="complete", parent=None, charged_s=1, checkpoints=[
        dict(block=1, file=block.name, sha256=digest(block)),
    ])
    (tmp_path / "run.json").write_text(json.dumps(run))
    output = tmp_path / "attempt"
    with pytest.raises(ValueError, match="Incompatible checkpoint"):
        pilot.train(output, tmp_path, 1, 1, resume=block, physics_device="cuda:0")
    with pytest.raises(ValueError, match="completed fresh run"):
        pilot.compare(output, tmp_path, 0, 1, physics_device="cuda:0")
    assert not output.exists()
