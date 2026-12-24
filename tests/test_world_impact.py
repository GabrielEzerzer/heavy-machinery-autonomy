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


def impact(
    device, bed, packets, hz=256, velocity=(0, 0, 0), outward=(0, 0), spill=False, shortening=0.0
):
    from hma.world import flight

    state = flight.allocate(1, 1 / hz, device)
    count = len(packets)
    mass = sum(p[3] for p in packets)
    state.particles[0, :count].assign(np.array(packets, dtype=float))
    state.velocity[0, :count].fill_(wp.vec3d(*velocity))
    state.outward[0, :count].fill_(wp.vec2(*outward))
    state.live.fill_(count)
    state.airborne.fill_(mass)
    if spill:
        launch = flight.Launch()
        launch.spill_end = 2
        state.launch.fill_(launch)
    height = wp.array(bed[None], dtype=float, device=device)
    compaction = wp.full_like(height, value=shortening)
    args = [state, height, wp.float64(DX)]
    for _ in range(hz):
        wp.launch(flight.advance, (1, count), [*args, wp.float64(1 / hz)], device=device)
        wp.launch(flight.land, 1, [*args, wp.float64(KG_PER_M), compaction], device=device)
        if state.error.numpy()[0] or not state.live.numpy()[0]:
            break
    after = height.numpy()[0].astype(float)
    delta = after - bed
    assert delta.min() >= 0
    airborne = state.airborne.numpy()[0]
    assert state.particles.numpy()[0, :, 3].sum() == pytest.approx(airborne)
    assert delta.sum() * KG_PER_M + airborne == pytest.approx(mass, abs=1e-6)
    gain = G * KG_PER_M * (delta * (bed + 0.5 * (delta + shortening))).sum()
    return state, delta, gain


def land(*args, **kwargs):
    state, delta, gain = impact(*args, **kwargs)
    assert state.error.numpy()[0] == 0
    assert state.airborne.numpy()[0] == 0
    np.testing.assert_array_equal(state.particles.numpy(), 0)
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


@pytest.mark.parametrize("hz", [256, 512])
@pytest.mark.parametrize(("slope", "cells"), [(0, 28), (0.5, 5)])
def test_grazing_spill_cannot_charge_the_bucket_after_launch(device, hz, slope, cells):
    x, _ = np.indices((11, 11))
    bed = (slope * DX * abs(x - 5)).astype(np.float32)
    z = 0.00025
    state, delta, _ = impact(device, bed, [(0.02, 0, z, 2)], hz, spill=True)
    assert state.error.numpy()[0] == 4
    assert state.live.numpy()[0] == 1
    assert state.launch.numpy()["spill_work"][0] == 0
    minimum = 2 / (2 * cells * KG_PER_M)
    assert state.required_work.numpy()[0] == pytest.approx(2 * G * (minimum - z))
    np.testing.assert_array_equal(delta, 0)


@pytest.mark.parametrize("slope", [0.0, 0.5])
def test_finite_layer_carries_the_energy_of_its_mass_centre(device, slope):
    x, _ = np.indices((11, 11))
    bed = (slope * DX * (x - 5)).astype(np.float32)
    mass = 2
    clearance = 0.00025
    thickness = mass / (SAND.density * DX * (5 * DX))
    centre = clearance + thickness / 2
    point, delta, _ = impact(device, bed, [(0, 0, clearance, mass)], outward=(1, 0))
    assert point.error.numpy()[0] == 4
    np.testing.assert_array_equal(delta, 0)
    layer, _, gain = land(device, bed, [(0, 0, centre, mass)], outward=(1, 0))
    assert mass * G * clearance < gain <= mass * G * centre + 1e-6
    assert layer.required_work.numpy()[0] == 0


def test_impact_accounts_for_mixing_with_a_shortened_column(device):
    bed = np.full((11, 11), -0.1, np.float32)
    state, delta, _ = impact(device, bed, [(0, 0, -0.075, 1)], shortening=0.1)
    assert state.error.numpy()[0] == 4
    np.testing.assert_array_equal(delta, 0)
    _, _, gain = land(device, bed, [(0, 0, -0.04, 1)], shortening=0.1)
    assert gain <= -0.04 * G


def test_simultaneous_impacts_respect_layers_already_deposited(device):
    bed = np.zeros((11, 11), np.float32)
    packet = (0, 0, 0.002, 1)
    _, first, _ = land(device, bed, [packet])
    state, delta, gain = impact(device, bed, [packet, packet])
    np.testing.assert_array_equal(delta, first)
    assert gain <= G * packet[2]
    assert state.error.numpy()[0] == 4
    assert state.required_work.numpy()[0] > 0
    assert state.airborne.numpy()[0] == 1


def test_immediate_pour_keeps_launch_impulse_and_cannot_charge_spill_work(device):
    from test_world_cutting import Bed

    bed = Bed(device, dx=DX, dt=1 / 256)
    bed.tool.inventory.assign(np.array([[1.0, 1, 0, 0]]))
    bed.step(0, 0, pitch=90)
    bed.tool.check()
    state = bed.tool._flight
    launch = state.launch.numpy()[0]
    assert launch["dumped"] == pytest.approx(1)
    assert launch["spill_work"] == state.required_work.numpy()[0] == 0
    assert state.airborne.numpy()[0] == state.live.numpy()[0] == 0
    speed = np.sqrt(2 * G * (0.68 - 0.4 * np.tan(np.pi / 6)))
    np.testing.assert_allclose(
        launch["momentum"], speed * np.array([-0.4, 0, -0.68]) / np.hypot(0.4, 0.68), atol=1e-6
    )
    height = bed.h.numpy()[0].astype(float)
    assert KG_PER_M * height.sum() == pytest.approx(1)
    assert 0 < G * KG_PER_M * (height**2).sum() <= speed**2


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


def pressed(device, bed, packets, *, lane=0, cheek=(0, 0, 0), speed=0.2):
    """Land side spill launched on earlier steps while the cutter's outlets sit `cheek` away."""
    from hma.world import flight

    state = flight.allocate(1, 1 / 256, device)
    x, y, z, mass = np.array(packets, dtype=float).T
    slots = flight.STREAMS * np.arange(len(packets)) + lane
    particles = state.particles.numpy()
    particles[0, slots] = np.column_stack([x, y, z, mass])
    state.particles.assign(particles)
    state.live.fill_(len(packets))
    state.airborne.fill_(mass.sum())
    side = np.array([0, 0.485, 0])
    launch = flight.Launch()
    launch.cutter = wp.vec3d(*(np.array(packets[0][:3]) - (2 * lane - 1) * side + cheek))
    launch.side = wp.vec3d(*side)
    launch.speed = wp.vec3d(speed, 0, 0)
    state.launch.fill_(launch)
    height = wp.array(bed[None], dtype=float, device=device)
    args = [state, height, wp.float64(DX)]
    wp.launch(
        flight.advance, state.particles.shape[:2], [*args, wp.float64(1 / 256)], device=device
    )
    wp.launch(flight.land, 1, [*args, wp.float64(KG_PER_M), wp.zeros_like(height)], device=device)
    after = height.numpy()[0].astype(float)
    gain = 0.5 * G * KG_PER_M * (after**2 - bed.astype(float) ** 2).sum()
    return state, after - bed, gain


@pytest.mark.parametrize("lane", [0, 1])
def test_spill_stacked_beside_the_cheek_charges_the_bucket_for_the_shortfall_once(device, lane):
    bed = np.zeros((11, 11), np.float32)
    packets = [(0, 0, -1e-5, 1)] * 3
    state, delta, gain = pressed(device, bed, packets, lane=lane)
    assert state.error.numpy()[0] == state.live.numpy()[0] == state.airborne.numpy()[0] == 0
    assert KG_PER_M * delta.sum() == pytest.approx(3, abs=1e-6)
    work = state.launch.numpy()["spill_work"][0]
    assert work == state.required_work.numpy()[0] == pytest.approx(gain + 3e-5 * G, rel=1e-4)


@pytest.mark.parametrize(
    "change",
    [dict(lane=2), dict(cheek=(0.08, 0, 0)), dict(cheek=(0, 0, 0.08)), dict(speed=0.02)],
    ids=["pour", "left behind", "lifted", "almost still"],
)
def test_bucket_cannot_pay_for_soil_it_no_longer_pushes(device, change):
    bed = np.zeros((11, 11), np.float32)
    state, delta, _ = pressed(device, bed, [(0, 0, -1e-5, 1)] * 3, **change)
    assert state.error.numpy()[0] == 4
    assert state.launch.numpy()["spill_work"][0] == 0
    np.testing.assert_array_equal(delta, 0)


def test_buried_spill_levels_lowest_reachable_columns_and_requests_work(device):
    from hma.world import flight

    bed = np.full((11, 11), 0.05, np.float32)
    bed[4:7, 5] = [-0.02, 0, 0.01]
    state, delta, gain = land(
        device, bed, [(0, 0, -0.05, 1)], velocity=(0.5, 0, 0), outward=(1, 0), spill=True
    )
    assert np.count_nonzero(delta) == 2
    level = (1 / KG_PER_M + 0.01) / 2
    np.testing.assert_allclose((bed + delta)[5:7, 5], level)
    assert state.required_work.numpy()[0] == pytest.approx(gain + 0.05 * G - 0.5 * 0.5**2)
    assert state.launch.numpy()["spill_work"][0] == state.required_work.numpy()[0]
    mask = wp.array([True], dtype=wp.bool, device=device)
    wp.launch(flight.clear, state.particles.shape[:2], [mask, state], device=device)
    assert state.required_work.numpy()[0] == 0
