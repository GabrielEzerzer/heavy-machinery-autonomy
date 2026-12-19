"""Check simulated lift to 2% of the sampled edge moment and one 4 kg bracket on refinement.
Keep the true ledge and chart discrepancies visible even when the solver matches its supports.
"""

import os

import numpy as np
import pytest

from hma.world.balance import locked_mass
from hma.world.excavator import Excavator
from hma.world.stability import Case, bracket, chart


@pytest.fixture(scope="module")
def rig():
    return Excavator()


def _check_release(row):
    assert row.held.seconds == 3 and not row.held.lifted
    assert row.held.gap_m <= 0.01 < row.lifted.gap_m
    assert row.lifted.seconds <= 3 and row.lifted.lifted
    assert row.lifted.kg - row.held.kg == 4
    assert (row.lifted.kg + row.held.kg) / 2 == pytest.approx(row.discrete_kg, rel=0.02)


@pytest.mark.parametrize("pose", ["Ready", "Reach"])
@pytest.mark.parametrize("side", [False, True])
def test_flat_pad_moments_and_refinement(rig, pose, side):
    coarse, fine = (bracket(Case(pose, side, hz=hz), rig=rig) for hz in (256, 512))
    for row in (coarse, fine):
        _check_release(row)
        assert abs(row.error) < 0.02
    assert abs(coarse.held.kg - fine.held.kg) <= 4
    bucket = rig.data.body("bucket")
    local = bucket.xmat.reshape(3, 3).T @ (coarse.load_m - bucket.xpos)
    np.testing.assert_allclose(local, [-0.4, 0, 0.55], atol=1e-10)
    axis = int(side)
    empty = locked_mass(rig.model, rig.data)
    total = empty.mass + coarse.predicted_kg
    first = empty.mass * empty.com[axis] + coarse.predicted_kg * coarse.load_m[axis]
    assert first / total == pytest.approx(1.245 if side else 1.44)
    assert coarse.centred_kg == pytest.approx(coarse.predicted_kg)
    shift = (coarse.shell_kg - coarse.predicted_kg) * (coarse.load_m[axis] - coarse.case.edge)
    assert shift / empty.mass == pytest.approx(0.0154, abs=0.0001)


@pytest.mark.parametrize(
    "side, ledge, first, last",
    [(False, 1.395, 0.72, 1.26), (True, 1.21375, 0.745, 1.12)],
)
def test_ledge_between_supports_lifts_early(rig, side, ledge, first, last):
    rows = [bracket(Case("Reach", side, ledge, n, clip=False), rig=rig) for n in (1, 2, 4)]
    for row in rows:
        _check_release(row)
        assert row.error < -0.10
    assert rows[0].last_support_m == pytest.approx(first)
    assert rows[2].last_support_m == pytest.approx(last)
    assert rows[0].error < rows[1].error < rows[2].error
    assert rows[0].predicted_kg == rows[2].predicted_kg
    clipped = bracket(Case("Reach", side, ledge, 1), rig=rig)
    _check_release(clipped)
    assert clipped.last_support_m == ledge
    assert abs(clipped.error) < 0.02


def test_ledge_aligned_with_support(rig):
    row = bracket(Case("Reach", True, 0.995, 2), rig=rig)
    _check_release(row)
    assert row.last_support_m == pytest.approx(row.case.ledge)
    assert abs(row.error) < 0.02


def test_maximum_reach_chart_uses_pin_height_and_excludes_hydraulics():
    rows = list(chart(side_line=1.245))
    assert len(rows) == 10
    assert sum(row.side for row in rows) == 6
    for row in rows:
        assert row.height_m == pytest.approx(1.5 * round(row.height_m / 1.5))
        assert row.pin_radius_m == pytest.approx(row.radius_m, abs=0.005)
        if row.side:
            assert 1.15 < row.predicted_kg / row.rated_kg < 1.20
        else:
            assert row.height_m <= 1.5 + 1e-9
            assert row.predicted_kg == pytest.approx(row.rated_kg, rel=0.03)
    roller = list(chart())
    for flat, centre in zip(rows, roller, strict=True):
        if flat.side:
            assert centre.predicted_kg < flat.predicted_kg
        else:
            assert flat == centre


@pytest.mark.skipif(os.environ.get("HMA_TEST_CUDA") != "1", reason="set HMA_TEST_CUDA=1")
@pytest.mark.parametrize("case", [Case("Reach", True), Case("Reach", False, 1.395, 1, 512)])
def test_cuda_lift_bracket(rig, case):
    cpu = bracket(case, rig=rig)
    gpu = bracket(case, rig=rig, device="cuda:0")
    _check_release(gpu)
    assert abs(cpu.held.kg - gpu.held.kg) <= 4
