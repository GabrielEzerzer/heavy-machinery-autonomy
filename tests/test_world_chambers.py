"""Quasi-static bucket cylinder with ideal port checks and adjustable return relief.
The bench assumes constant mid-stroke compliance and a frictionless piston.
"""

import numpy as np
import pytest

from hma.machine import cylinders
from hma.world.chambers import energy, sweep

STROKE = 0.855
AREA = np.array(cylinders.areas("bucket"))
SIGNED_AREA = AREA * [1, -1]
C = (0.001 + 0.5 * STROKE * AREA) / 1.1e9
LIMIT = np.full(2, cylinders.MAIN_RELIEF)


def test_sweep_integrates_ramps_and_plateaus_without_mutation():
    pressure = np.full((6, 2), 8e6)
    compliance = np.arange(1, 7)[:, None] * 1e-12
    limit = np.array([12e6, 16e6])
    volume = compliance * np.array([[0, 0], [4, -4], [8, -8], [32, -16], [-12, 16], [-4, 8]]) * 1e6
    for array in (pressure, compliance, volume, limit):
        array.setflags(write=False)
    result = sweep(pressure, volume, compliance, limit)
    for field in result:
        assert isinstance(field, np.ndarray) and field.shape == (6, 2)
    np.testing.assert_allclose(
        result.pressure / 1e6, [[8, 8], [4, 12], [0, 16], [0, 16], [12, 0], [12, 0]], atol=1e-12
    )
    np.testing.assert_allclose(
        result.mean / 1e6, [[8, 8], [6, 10], [4, 12], [1, 14], [12 - 2 / 3, 2], [10, 4]]
    )
    relief = np.zeros_like(pressure)
    relief[3, 1], relief[4, 0] = 32e-6, 40e-6
    makeup = np.zeros_like(pressure)
    makeup[3, 0], makeup[4, 1] = 96e-6, 40e-6
    np.testing.assert_allclose(result.relief, relief, atol=1e-18)
    np.testing.assert_allclose(result.makeup, makeup, atol=1e-18)
    np.testing.assert_allclose(
        compliance * (pressure - result.pressure), volume + result.relief - result.makeup
    )
    assert energy(pressure, compliance) - energy(result.pressure, compliance) == pytest.approx(
        np.sum(result.mean * volume + limit * result.relief)
    )

    first = sweep(pressure, 0.37 * volume, compliance, limit)
    last = sweep(first.pressure, 0.63 * volume, compliance, limit)
    np.testing.assert_allclose(last.pressure, result.pressure, atol=1e-8)
    np.testing.assert_allclose(first.relief + last.relief, result.relief, atol=1e-18)
    np.testing.assert_allclose(first.makeup + last.makeup, result.makeup, atol=1e-18)
    np.testing.assert_allclose(0.37 * first.mean + 0.63 * last.mean, result.mean)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, -1])
def test_rejects_invalid_chambers(bad):
    p = np.array([0, 1])
    for fn in (energy, lambda p, c: sweep(p, 0, c, 2)):
        with pytest.raises(ValueError):
            fn([bad, 1], C)
        with pytest.raises(ValueError):
            fn(p, [1, bad])
        with pytest.raises(ValueError):
            fn(p, 0)
    with pytest.raises(ValueError):
        sweep(p, 0, C, [bad, 2])
    if not np.isfinite(bad):
        with pytest.raises(ValueError):
            sweep(p, [0, bad], C, LIMIT)
    with pytest.raises(ValueError):
        sweep(p, 0, C, 0.5)
    with pytest.raises(ValueError):
        sweep(p, 0, C, [0, 2])


def test_blocked_fill_stores_energy_then_vents_at_relief():
    fill = np.array([0.0001, 0])
    first = sweep(np.zeros(2), -fill, C, LIMIT)
    np.testing.assert_allclose(first.pressure, fill / C)
    np.testing.assert_array_equal(first.relief, 0)
    assert energy(first.pressure, C) == pytest.approx(0.5 * fill[0] ** 2 / C[0])
    second = sweep(first.pressure, -fill, C, LIMIT)
    assert second.pressure[0] == LIMIT[0]
    spill = 2 * fill[0] - C[0] * LIMIT[0]
    assert second.relief[0] == pytest.approx(spill)
    work = (first.mean + second.mean) @ fill
    assert work == pytest.approx(0.5 * C[0] * LIMIT[0] ** 2 + LIMIT[0] * spill)


def _loaded_motion(pressure, inlet, supplied, load, limits):
    direction = 1 if inlet == 0 else -1
    low, high = 0.0, STROKE
    for _ in range(50):
        distance = (low + high) / 2
        volume = SIGNED_AREA * direction * distance - supplied
        motion = sweep(pressure, volume, C, limits)
        if direction * (motion.pressure @ SIGNED_AREA) > load:
            low = distance
        else:
            high = distance
    return direction * distance, motion


def test_loaded_extension_hold_and_reversal():
    load = 60_000
    flow = 60 / 60_000
    back = 2e6
    areas = np.pi * np.array([50**2, 50**2 - 35**2]) * 1e-6
    pressure = np.zeros(2)
    for inlet, outlet, direction in [(0, 1, 1), (1, 0, -1)]:
        target = np.full(2, back)
        target[inlet] = (load + back * areas[outlet]) / areas[inlet]
        charge = (target - pressure) * C
        fill = sweep(pressure, -charge, C, LIMIT)
        pump = fill.mean @ np.maximum(charge, 0)
        drain = fill.mean @ np.maximum(-charge, 0)
        assert pump - drain == pytest.approx(energy(fill.pressure, C) - energy(pressure, C))
        if inlet == 1:
            assert drain > 0
        hold = sweep(fill.pressure, np.zeros(2), C, LIMIT)
        np.testing.assert_array_equal(hold.pressure, fill.pressure)
        assert hold.mean @ SIGNED_AREA == pytest.approx(direction * load)
        for offset in (-0.0001, 0.0001):
            moved = sweep(hold.pressure, SIGNED_AREA * offset, C, LIMIT)
            restoring = moved.pressure @ SIGNED_AREA - direction * load
            assert restoring == pytest.approx(-offset * np.sum(areas**2 / C))

        limits = LIMIT.copy()
        limits[outlet] = back
        pressure = hold.pressure
        travel = work = 0.0
        for duration in (1, STROKE * areas[inlet] / flow - 1):
            supplied = np.zeros(2)
            supplied[inlet] = flow * duration
            dx, motion = _loaded_motion(pressure, inlet, supplied, load, limits)
            assert dx / duration == pytest.approx(direction * flow / areas[inlet])
            assert motion.mean @ SIGNED_AREA == pytest.approx(direction * load)
            np.testing.assert_allclose(motion.pressure, target)
            np.testing.assert_array_equal(motion.makeup, 0)
            assert motion.relief[outlet] == pytest.approx(abs(dx) * areas[outlet])
            output = (motion.mean @ SIGNED_AREA) * dx
            stored = energy(motion.pressure, C) - energy(pressure, C)
            assert motion.mean @ supplied == pytest.approx(output + stored + limits @ motion.relief)
            pressure = motion.pressure
            travel += dx
            work += output
        assert travel == pytest.approx(direction * STROKE)
        assert work == pytest.approx(51_300)


def test_gravity_lowering_returns_oil_and_draws_makeup_without_pump_work():
    weight = 6000 * 9.81
    brake = weight / AREA[0]
    pressure = np.array([brake, 0])
    motion = sweep(pressure, -STROKE * SIGNED_AREA, C, [brake, LIMIT[1]])
    np.testing.assert_array_equal(motion.pressure, pressure)
    np.testing.assert_allclose(motion.makeup, [0, STROKE * AREA[1]])
    np.testing.assert_allclose(motion.relief, [STROKE * AREA[0], 0])
    assert -(motion.mean @ SIGNED_AREA) * STROKE == pytest.approx(-weight * STROKE)
    assert brake * motion.relief[0] == pytest.approx(weight * STROKE)
