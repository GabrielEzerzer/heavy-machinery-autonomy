import json

import numpy as np
import pytest

from hma.world.scoring import score


def _job(dx=0.1):
    initial = np.arange(8, dtype=np.float32).reshape(2, 4) / 8 - 0.5
    target = initial.copy()
    target[:, 0] -= [0.125, 0.1875]
    height = target.copy()
    height[0, 2] += 0.3125
    mass = 0.3125 * dx**2 * 1600
    return dict(
        initial=initial,
        target=target,
        excavation=target < initial,
        receiving=np.indices(initial.shape)[1] == 2,
        height=height,
        compaction=np.zeros_like(height),
        inventory=np.array([mass, 0, 0, mass]),
        airborne=0,
        dx=dx,
        density=1600,
    )


@pytest.mark.parametrize("dx", [0.1, 0.05, 0.025])
def test_nonflat_trench_and_compacted_delivery_after_rehandling(dx):
    job = _job(dx)
    mass = job["inventory"][0]
    job["inventory"] = [2 * mass, 0, mass / 2, 1.5 * mass]
    job["height"][0, 2] -= 0.03125
    job["compaction"][0, 2] = 0.03125
    result = score(**job)
    assert result["complete"] is True
    assert result["target_m3"] == pytest.approx(0.3125 * dx**2)
    assert result["delivered_kg"] == pytest.approx(mass)
    assert result["spilled_kg"] == pytest.approx(mass / 2)
    assert result["compaction_m3"] == pytest.approx(0.03125 * dx**2)
    assert result["missing_m3"] == result["overdig_m3"] == result["mass_error_kg"] == 0
    assert all(type(v) in (float, bool) for v in result.values())
    json.dumps(result, allow_nan=False)


def test_ruts_can_match_grade_without_removing_any_soil():
    job = _job()
    job["height"] = job["target"]
    job["compaction"] = job["initial"] - job["target"]
    job["inventory"] = np.zeros(4)
    result = score(**job)
    assert not result["complete"]
    assert result["max_grade_error_m"] == 0
    assert result["max_excess_soil_m"] == 0.1875
    assert result["missing_m3"] == result["target_m3"]
    assert result["delivered_kg"] == result["min_cut_fraction"] == 0


@pytest.mark.parametrize(("error", "complete"), [(0.01, True), (0.02, False)])
def test_matched_high_and_low_patches_do_not_cancel(error, complete):
    job = _job()
    job["height"][:, 0] += [error, -error]
    result = score(**job)
    assert result["complete"] is complete
    assert result["missing_m3"] == pytest.approx(error * 0.01)
    assert result["overdig_m3"] == pytest.approx(error * 0.01)


def test_one_shallow_untouched_cell_fails_even_within_volume_and_grade_limits():
    job = _job()
    job["target"][0, 1] -= 0.01
    job["excavation"][0, 1] = True
    result = score(**job)
    assert result["missing_m3"] < 0.05 * result["target_m3"]
    assert result["max_grade_error_m"] < 0.05
    assert result["min_cut_fraction"] == 0
    assert not result["complete"]


@pytest.mark.parametrize("column", [0, 1, 2])
def test_settlement_only_affects_grade_in_requested_trench(column):
    job = _job()
    job["height"][1, column] -= 0.0625
    job["compaction"][1, column] = 0.0625
    result = score(**job)
    assert result["max_grade_error_m"] == (0.0625 if column == 0 else 0)
    assert result["complete"] == (column != 0)


@pytest.mark.parametrize("dx", [0.1, 0.05, 0.025])
def test_millimetre_residue_at_tapered_bank_and_rut_outside_trench(dx):
    from hma.world.scenario import Scenario

    job = Scenario(0)
    initial, target = job.bed(dx), job.target(dx)
    trench, receiving = job.masks(dx)
    height = np.minimum(initial.astype(float), target.astype(float) + 0.001)
    cut = (initial - height).sum()
    height[receiving] += cut / receiving.sum()
    kg = cut * 1600 * dx**2
    c = np.zeros_like(height)
    c[0, 0] = 0.09
    result = score(
        initial, target, trench, receiving, height - c, c, [kg, 0, 0, kg], 0, dx=dx, density=1600
    )
    assert result["complete"] and result["min_cut_fraction"] == 0
    assert result["max_grade_error_m"] == pytest.approx(0.001)


def test_net_receiving_gain_and_off_target_cuts_include_every_cell():
    job = _job()
    job["height"][1, 2] -= 0.003
    job["height"][1, 3] += 0.003
    result = score(**job)
    assert result["delivered_kg"] == pytest.approx(5 - 0.048)
    assert result["other_fill_kg"] == pytest.approx(0.048, abs=1e-6)
    assert result["off_target_m3"] == pytest.approx(0.006 * 0.01, abs=1e-9)
    assert not result["complete"]


def test_release_does_not_count_as_delivery_when_spoil_lands_elsewhere():
    job = _job()
    job["height"] = job["target"].copy()
    job["height"][1, 3] += 0.3125
    result = score(**job)
    assert result["other_fill_kg"] == pytest.approx(result["released_kg"])
    assert result["delivered_kg"] == 0
    assert not result["complete"]


def test_delivery_minimum_still_applies_within_ledger_roundoff():
    job = _job(0.025)
    job["height"][0, 2] -= 0.03125
    result = score(**job)
    assert result["missing_m3"] == result["off_target_m3"] == 0
    assert result["mass_error_kg"] == pytest.approx(-0.03125)
    assert not result["complete"]


@pytest.mark.parametrize(("held", "air"), [(0.01, 0), (0, 0.01)])
def test_small_load_still_in_transit_prevents_completion(held, air):
    job = _job()
    job["height"][0, 2] -= (held + air) / 16
    job["inventory"] = [5, held, 0, 5 - held]
    job["airborne"] = air
    result = score(**job)
    assert result["mass_error_kg"] == pytest.approx(0, abs=1e-6)
    assert not result["complete"]


@pytest.mark.parametrize("cut", [5, 200])
@pytest.mark.parametrize("ledger", ["ground", "flow"])
def test_both_mass_balances_use_larger_of_absolute_and_relative_limits(cut, ledger):
    job = _job()
    limit = max(0.1, 0.001 * cut)
    for scale in [0.9, 1.1]:
        error = scale * limit
        job["inventory"] = [cut, 0, 0, cut]
        if ledger == "ground":
            job["height"][0, 2] = job["initial"][0, 2] + (5 + error) / 16
        else:
            job["inventory"][3] -= error
        if scale < 1:
            score(**job)
        else:
            with pytest.raises(ValueError, match="inventory"):
                score(**job)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("density", 0),
        ("dx", np.inf),
        ("airborne", -1),
        ("airborne", [0]),
        ("inventory", [5, 0, 0]),
        ("inventory", [5, 0, -1, 6]),
        ("height", np.full((2, 4), np.nan)),
        ("initial", np.zeros((2, 1))),
        ("compaction", np.full((2, 4), -0.01)),
        ("receiving", np.ones((2, 4))),
        ("receiving", np.ones((2, 4), bool)),
        ("excavation", np.zeros((2, 4), bool)),
        ("target", np.full((2, 4), -1)),
        ("target", np.ones((2, 4))),
    ],
)
def test_invalid_input(key, value):
    with pytest.raises(ValueError):
        score(**(_job() | {key: value}))


def test_air_requires_a_release_even_when_both_ledgers_balance():
    job = _job()
    job["height"] = job["target"]
    job["inventory"] = [4, 4, 0, 0]
    job["airborne"] = 1
    with pytest.raises(ValueError, match="inventory"):
        score(**job)
