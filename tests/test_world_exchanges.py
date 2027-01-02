"""Check physical exchanges separately, including a transient invisible at landing."""

import json

import numpy as np
import pytest

pytest.importorskip("warp")

from hma.world import flight, payload
from hma.world.cutting import Cutting
from hma.world.exchanges import exchanges


@pytest.mark.parametrize("dx,hz", [(0.1, 256), (0.05, 256), (0.025, 512)])
def test_exchanges(dx, hz):
    report = exchanges(dx, hz)
    json.dumps(report, allow_nan=False)
    assert not report["failures"]
    events = report["events"]
    assert events["pickup"]["load_J"] > 0
    assert events["carry"]["work_J"] > events["carry"]["delta_J"] > 0
    assert events["spill"]["packets"] == 2
    assert events["release"]["packets"] == flight.STREAMS - 2
    assert events["flight"]["steps"] > 1
    assert events["pour"]["kg"] == pytest.approx(120.0)
    assert events["pour"]["variance_m2"] == pytest.approx(0.85**2 / 12)
    assert events["pour"]["worst_kg"] < 1.5
    assert report["controls"]["concentrated"]["worst_kg"] > 100
    assert events["impact"]["bed_Ns"][:2] == pytest.approx([2, -0.5])
    assert events["impact"]["excess_J"] < -20
    controls = report["controls"]
    assert controls["no_recoil"]["error_Ns"] > 1
    kick = controls["one_step_kick"]
    assert kick["delta_J"] == pytest.approx(0, abs=1e-10)
    assert kick["excess_J"] == pytest.approx(1.25)
    assert kick["error_Ns"] == pytest.approx(1)


def test_missing_pickup_cannot_pass_with_zero_residuals(monkeypatch):
    apply = Cutting.apply

    def skip_draw(self, height, compaction, pose, velocity, wrench):
        if self.inventory.numpy()[0, 1] or velocity.numpy()[0, 1, 3] >= 0:
            apply(self, height, compaction, pose, velocity, wrench)

    monkeypatch.setattr(Cutting, "apply", skip_draw)
    assert exchanges()["failures"] == ["pickup missing"]


@pytest.mark.parametrize("fault", ["error_Nms", "load_error_J"])
def test_zero_work_torque_or_erased_spring_energy(monkeypatch, fault):
    apply = payload.Payload.apply

    def damaged(self, pose, velocity, inventory, wrench, flight=None):
        apply(self, pose, velocity, inventory, wrench, flight)
        if inventory.numpy()[0, 1] == 250:
            if fault == "error_Nms":
                wrench.numpy()[0, 1, 0] += 100
            else:
                self._loads.numpy()["offset"][:] = 0

    monkeypatch.setattr(payload.Payload, "apply", damaged)
    assert exchanges()["failures"] == [f"carry {fault}"]


def test_clump_laid_beside_where_it_landed_is_caught(monkeypatch):
    apply = Cutting.apply

    def shifted(self, height, compaction, pose, velocity, wrench):
        airborne = self.airborne.numpy()[0]
        apply(self, height, compaction, pose, velocity, wrench)
        if airborne == 2 and not self.airborne.numpy()[0]:
            height.numpy()[0] = np.roll(height.numpy()[0], 1, axis=0)

    monkeypatch.setattr(Cutting, "apply", shifted)
    assert exchanges()["failures"] == ["impact error_m"]
