"""Impact work from the change in gravitational potential of the soil columns."""

import os

import numpy as np
import pytest

from hma.world.material import SAND

wp = pytest.importorskip("warp")

DX = 0.1
KG_PER_M = SAND.density * DX**2
G = 9.81


@pytest.fixture(params=["cpu", "cuda:0"] if os.environ.get("HMA_TEST_CUDA") == "1" else ["cpu"])
def device(request):
    return request.param


def land(device, bed, packets, hz=256, velocity=(0, 0, 0), outward=(0, 0)):
    from hma.world import flight

    state = flight.allocate(1, 1 / hz, device)
    count = len(packets)
    mass = sum(p[3] for p in packets)
    state.particles[0, :count].assign(np.array(packets, dtype=float))
    state.velocity[0, :count].fill_(wp.vec3d(*velocity))
    state.outward[0, :count].fill_(wp.vec2(*outward))
    state.live.fill_(count)
    state.airborne.fill_(mass)
    height = wp.array(bed[None], dtype=float, device=device)
    args = [state, height, wp.float64(DX)]
    for _ in range(hz):
        wp.launch(flight.advance, (1, count), [*args, wp.float64(1 / hz)], device=device)
        wp.launch(flight.land, 1, [*args, wp.float64(KG_PER_M)], device=device)
        if not state.live.numpy()[0]:
            break
    assert state.error.numpy()[0] == 0
    assert state.airborne.numpy()[0] == 0
    np.testing.assert_array_equal(state.particles.numpy(), 0)
    after = height.numpy()[0].astype(float)
    delta = after - bed
    assert delta.min() >= 0
    assert delta.sum() * KG_PER_M == pytest.approx(mass, abs=1e-6)
    gain = G * KG_PER_M * (delta * (bed + 0.5 * delta)).sum()
    return state, delta, gain


@pytest.mark.parametrize("hz", [256, 512])
def test_short_drop_in_stable_trench(device, hz):
    x, _ = np.indices((11, 11))
    bed = (0.5 * DX * abs(x - 5)).astype(np.float32)
    state, _, gain = land(device, bed, [(0.025, 0.032, 0.01, 1)], hz)
    assert gain <= G * 0.01 + 1e-6
    assert state.required_work.numpy()[0] == 0


@pytest.mark.parametrize("centre", [5, 10])
def test_dissipative_flat_impact_preserves_spread_at_centre_and_edge(device, centre):
    bed = np.zeros((11, 11), np.float32)
    x = DX * (centre - 5)
    state, delta, gain = land(device, bed, [(x, x, 0, 1)], velocity=(1, 0, 0), outward=(1, 0))
    i, j = np.indices(bed.shape) - centre
    weights = np.maximum(0, 3 - np.hypot(i, j)) * np.maximum(0, 0.75 + i)
    np.testing.assert_allclose(delta, weights / (KG_PER_M * weights.sum()), atol=1e-8)
    assert 0 < gain < 0.5
    assert state.required_work.numpy()[0] == 0


def test_short_drop_at_corner_uses_only_available_low_ground(device):
    x, _ = np.indices((11, 11))
    bed = (-0.25 + 0.5 * DX * x).astype(np.float32)
    state, delta, gain = land(device, bed, [(-0.5, -0.5, -0.235, 1)])
    assert gain <= G * -0.235 + 1e-6
    assert state.required_work.numpy()[0] == 0
    np.testing.assert_array_equal(delta[3:, :], 0)
    np.testing.assert_array_equal(delta[:, 3:], 0)


def test_simultaneous_impacts_pay_for_layers_already_deposited(device):
    bed = np.zeros((11, 11), np.float32)
    state, delta, gain = land(device, bed, [(0, 0, 0, 1), (0, 0, 0, 1)])
    depth = 2 / (25 * KG_PER_M)
    np.testing.assert_allclose(delta[3:8, 3:8], depth)
    assert gain == pytest.approx(2 * G * depth / 2)
    assert state.required_work.numpy()[0] == pytest.approx(gain)


def test_immediate_spill_onto_a_high_bank_charges_the_moving_bucket(device):
    from test_world_cutting import Bed

    bed = Bed(device, dx=DX, dt=1 / 256)
    soil = np.zeros(bed.h.shape, dtype=np.float32)
    soil[:, :, 96:104] = -0.2
    bed.h.assign(soil)
    bed.step(0, -0.25)
    work = 0.0
    for i in range(1, 257):
        bed.step(0.2 * i / 256, -0.25, velocity=(0.2, 0, 0))
        work -= bed.f.numpy()[0, 1, 3] * 0.2 / 256
    assert bed.tool.inventory.numpy()[0, 2] > 10
    assert bed.tool.airborne.numpy()[0] == 0
    potential = 0.5 * G * KG_PER_M * (bed.h.numpy().astype(float) ** 2 - soil.astype(float) ** 2)
    assert work >= potential.sum() - 0.001
    assert bed.tool._flight.required_work.numpy()[0] < 1e-6


def test_buried_spill_levels_lowest_reachable_columns_and_reports_unpaid_work(device):
    from hma.world import flight

    bed = np.full((11, 11), 0.05, np.float32)
    bed[4:7, 5] = [-0.02, 0, 0.01]
    state, delta, gain = land(device, bed, [(0, 0, -0.05, 1)], velocity=(0.5, 0, 0), outward=(1, 0))
    assert np.count_nonzero(delta) == 2
    level = (1 / KG_PER_M + 0.01) / 2
    np.testing.assert_allclose((bed + delta)[5:7, 5], level)
    assert state.required_work.numpy()[0] == pytest.approx(gain + 0.05 * G - 0.5 * 0.5**2)
    mask = wp.array([True], dtype=wp.bool, device=device)
    wp.launch(flight.clear, state.particles.shape[:2], [mask, state], device=device)
    assert state.required_work.numpy()[0] == 0
