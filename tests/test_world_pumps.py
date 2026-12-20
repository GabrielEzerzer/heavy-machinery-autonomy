"""Analytic flow and power balances for the shared main pumps."""

import numpy as np
import pytest

from hma.world.pumps import allocate


def test_neutral_with_trapped_loads():
    supply = allocate([34.3e6, 12e6], [0, 0])
    assert supply.pressure == 0
    np.testing.assert_array_equal(supply.flow, [0, 0])
    assert supply.shaft == supply.loss == 3_000
    assert not supply.limited


def test_unlimited_metering_and_pump_losses():
    request = np.array([[0.001, 0.0005], [0, 0]])
    supply = allocate([[9.4e6, 2e6], [34.3e6, 0]], request, priority=request > 0.0005)
    assert not supply.limited
    np.testing.assert_array_equal(supply.flow, request)
    assert supply.pressure == 10e6
    assert supply.shaft == pytest.approx(3_000 + 15_000 / 0.85)
    assert supply.loss == pytest.approx(supply.shaft - 10_400)


def test_priority_preserves_requests_at_full_capacity():
    request = np.array([153, 57]) / 60_000
    supply = allocate([0, 0], request, priority=[True, False])
    assert not supply.limited
    np.testing.assert_array_equal(supply.flow, request)


@pytest.mark.parametrize("demand", [0.002, 1e308])
def test_zero_load_at_full_displacement(demand):
    supply = allocate([0, 0], [demand, demand])
    assert supply.limited is True
    assert supply.pressure == 0.6e6
    np.testing.assert_allclose(supply.flow * 60_000, [105, 105])
    assert supply.shaft == supply.loss == pytest.approx(3_000 + 2_100 / 0.85)


def test_power_limited_at_main_relief():
    request = np.array([0.0005, 0.0015])
    supply = allocate([34.3e6, 1e6], request)
    assert supply.limited
    assert supply.pressure == 34.3e6
    np.testing.assert_allclose(supply.flow, np.array([0.25, 0.75]) * 52_700 / 34.3e6)
    np.testing.assert_array_equal(request, [0.0005, 0.0015])
    assert supply.shaft == pytest.approx(65_000)
    assert supply.loss == pytest.approx(65_000 - (34.3e6 + 3e6) * supply.flow[0])


@pytest.mark.parametrize(
    ("power", "expected"),
    [(43_000, [[20, 40], [15, 45]]), (np.float32(13_000), [[10, 20], [0, 0]])],
)
def test_priority_shares_each_group_proportionally(power, expected):
    supply = allocate(
        [[2e6, 2e6], [16.4e6, 3e6]],
        np.array([[20, 40], [30, 90]]) / 60_000,
        power=power,
        priority=[[True, True], [False, False]],
    )
    assert supply.limited is True
    assert supply.pressure == 17e6
    assert supply.shaft == pytest.approx(power)
    np.testing.assert_allclose(supply.flow * 60_000, expected)


@pytest.mark.parametrize(
    ("pressure", "flow"),
    [
        ([0], [[0]]),
        ([-1], [0]),
        ([34.4e6], [0]),
        ([np.nan], [0]),
        ([0], [-1]),
        ([0], [np.nan]),
        ([0], [np.inf]),
    ],
)
def test_invalid_branch(pressure, flow):
    with pytest.raises(ValueError):
        allocate(pressure, flow)


@pytest.mark.parametrize(
    "options",
    [
        {"power": 3_000},
        {"power": np.inf},
        {"power": np.nan},
        {"priority": [False, True]},
        {"priority": [1]},
    ],
)
def test_invalid_supply_options(options):
    with pytest.raises(ValueError):
        allocate([0], [0], **options)
