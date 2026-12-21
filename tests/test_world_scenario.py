"""Check physical grid registration and commanded bucket paths independently of soil dynamics."""

import json
from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from hma.machine.kinematics import JOINT_LIMITS, forward_kinematics
from hma.world.dig import FPS, schedule
from hma.world.material import SOILS
from hma.world.scenario import Scenario
from hma.world.surface import CELL_SIZES


def test_case_identity_and_validation():
    job = Scenario(2**32 - 1, "test", "clay")
    with pytest.raises(FrozenInstanceError):
        job.seed = 0
    for seed in (-1, 2**32, 1.0, False, np.int32(1), "7"):
        with pytest.raises(ValueError, match="seed"):
            Scenario(seed)
    for split in ("val", None, ["test"]):
        with pytest.raises(ValueError, match="split"):
            Scenario(0, split)
    for material in ("mud", None, ["sand"]):
        with pytest.raises(ValueError, match="material"):
            Scenario(0, material=material)
    for stream in (-1, True, 0.1):
        with pytest.raises(ValueError, match="stream"):
            job.rng(stream)
    for dx in (0.2, 0, np.nan, [0.1]):
        with pytest.raises(ValueError, match="cell size"):
            job.target(dx)
    p = json.loads(json.dumps(job.parameters(), allow_nan=False))
    assert (p["seed"], p["split"], p["material"]) == (job.seed, job.split, job.material)
    for name in SOILS:
        assert replace(job, material=name).parameters() == {**p, "material": name}


def test_repeatable_streams_and_independent_cases():
    job = Scenario(19)
    stream = job.rng(10)
    expected = stream.integers(2**32, size=4)
    np.testing.assert_array_equal(expected, [3500721703, 3088799267, 3747830395, 1562215301])
    assert not np.array_equal(expected, job.rng(11).integers(2**32, size=4))
    rows = job.commands()
    bed = job.bed(0.1)
    stream.random(90)
    np.testing.assert_array_equal(job.rng(10).integers(2**32, size=4), expected)
    np.testing.assert_array_equal(job.bed(0.1), bed)
    np.testing.assert_array_equal(Scenario(19, "train", "sand").commands(), rows)
    for other in (Scenario(20), Scenario(19, "validation"), Scenario(19, "test")):
        assert not np.array_equal(other.rng(10).integers(2**32, size=4), expected)
        assert not np.array_equal(other.bed(0.1), bed)
        assert not np.array_equal(other.masks(0.1)[0], job.masks(0.1)[0])
        assert not np.array_equal(other.commands()[:, 1:4], rows[:, 1:4])
        assert not np.array_equal(other.commands()[:, 4:], rows[:, 4:])


def test_paired_conditions_keep_site_fixed():
    base = Scenario(51, "test")
    moved = replace(base, motion_seed=0)
    noisy = replace(base, sensor_seed=0)
    for job in (moved, noisy):
        np.testing.assert_array_equal(job.bed(0.1), base.bed(0.1))
        np.testing.assert_array_equal(job.target(0.1), base.target(0.1))
        assert job.specification() == base.specification()
    assert not np.array_equal(moved.commands(challenge=True), base.commands(challenge=True))
    np.testing.assert_array_equal(noisy.commands(challenge=True), base.commands(challenge=True))
    assert base.rng(10).random() == moved.rng(10).random() != noisy.rng(10).random()


def test_challenges_preserve_stopped_belts_and_forward_travel():
    for seed in range(6):
        job = Scenario(seed)
        speed = job.commands()[:, 4:]
        varied = job.commands(challenge=True)[:, 4:]
        np.testing.assert_array_equal(varied == 0, speed == 0)
        assert varied.min() == 0 and np.abs(varied - speed).max() <= 0.06


@pytest.mark.parametrize("dx", CELL_SIZES)
def test_absolute_grade_and_work_areas(dx):
    job = Scenario(19)
    p = job.parameters()
    bed, target = job.bed(dx), job.target(dx)
    trench, receiving = job.masks(dx)
    n = round(20 / dx)
    assert bed.shape == target.shape == trench.shape == receiving.shape == (n, n)
    assert bed.dtype == target.dtype == np.float32
    assert trench.dtype == receiving.dtype == bool
    assert not (trench & receiving).any()
    centres = (np.arange(n) + 0.5) * dx - 10
    assert not bed[np.ix_(abs(centres) <= 2, abs(centres) <= 1.5)].any()
    assert bed.min() < 0 < bed.max()
    assert np.ptp(bed[trench]) > 0.01
    for axis in (0, 1):
        assert np.max(abs(np.diff(bed, axis=axis))) < 0.1 * dx
    np.testing.assert_array_equal(target < bed, trench)
    np.testing.assert_array_equal(target[~trench], bed[~trench])
    for axis in (0, 1):
        assert np.max(abs(np.diff(target, axis=axis))) <= 0.401 * dx
    assert (receiving == (centres > 2)).all()
    area = (p["far_m"] - p["near_m"]) * p["width_m"]
    assert (target == np.float32(p["floor_m"])).sum() * dx**2 == pytest.approx(area, rel=0.02)
    coarse = bed.reshape(200, n // 200, 200, n // 200).mean(axis=(1, 3))
    np.testing.assert_allclose(coarse, job.bed(0.1), atol=0.0001)


def test_draws_follow_the_job_and_keep_schedule_limits():
    reference, stages = schedule()
    stages = np.array(stages)
    lower, upper = np.array(list(JOINT_LIMITS.values())).T
    for seed in (0, 1, 2, 19, 2**32 - 1):
        job = Scenario(seed)
        p = job.parameters()
        trench, receiving = job.masks(0.1)
        rows = job.commands()
        varied = job.commands(challenge=True)
        np.testing.assert_array_equal(varied, job.commands(challenge=True))
        assert ((lower <= varied[:, 1:4]) & (varied[:, 1:4] <= upper)).all()
        assert np.max(abs(np.diff(varied[:, :4], axis=0))) * FPS < 0.6
        assert (np.abs(varied - rows).reshape(-1, FPS * 6).max(axis=1) > 0).sum() == 70
        assert rows.shape == reference.shape == (72 * FPS, 6)
        assert np.isfinite(rows).all()
        assert ((lower <= rows[:, 1:4]) & (rows[:, 1:4] <= upper)).all()
        assert np.max(abs(rows[:, 0])) < np.pi / 2
        assert np.max(abs(np.diff(rows[:, :4], axis=0))) * FPS < 0.5
        np.testing.assert_array_equal(rows[:, 4], rows[:, 5])
        np.testing.assert_array_equal(rows[:, 4] > 0, reference[:, 4] > 0)
        assert rows[:, 4].min() == 0
        assert rows[:, 4].max() == pytest.approx(p["travel_mps"])
        assert rows[:, 4].max() <= 0.75
        parked = np.isin(stages, ["Settle", "Dump 1", "Dump 2", "Hold"])
        np.testing.assert_array_equal(rows[parked], reference[parked])
        tip, _ = forward_kinematics(rows[:, :4])
        ix, iy = np.floor((tip[:, :2] + 10) / 0.1).astype(int).T
        assert p["floor_m"] < p["first_floor_m"] < 0
        for i, floor in enumerate((p["first_floor_m"], p["floor_m"]), 1):
            draw = stages == f"Cut {i}"
            dump = stages == f"Dump {i}"
            assert trench[ix[draw], iy[draw]].all()
            assert receiving[ix[dump], iy[dump]].all()
            np.testing.assert_allclose(tip[draw, 2], floor, atol=1e-10)
            assert (np.diff(tip[draw, 0]) < 0).all()
