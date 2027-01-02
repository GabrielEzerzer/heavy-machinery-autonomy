"""Impact work from the change in gravitational potential of the soil columns."""

from functools import cache

import numpy as np
import pytest

from hma.world.material import SAND

wp = pytest.importorskip("warp")

DX = 0.1
KG_PER_M = SAND.density * DX**2
G = 9.81


@cache
def _landing():
    from hma.world import flight

    @wp.kernel(module="unique")
    def kernel(
        air: flight.Flight,
        h: wp.array3d(dtype=float),
        c: wp.array3d(dtype=float),
        parts: wp.array4d(dtype=float),
        uneven: wp.array(dtype=float),
        dx: wp.float64,
        dt: wp.float64,
        kg: wp.float64,
        change: wp.array(dtype=wp.float64),
    ):
        w, lane = wp.tid()
        for k in range(wp.where(lane == 0, air.particles.shape[1], 0)):
            if air.particles[w, k, 3] != wp.float64(0.0):
                air.hits[w, air.count[w]] = k
                air.count[w] += 1
        flight.wait_block()
        flight.resolve(air, h, c, parts, uneven, dx, dt, kg, change, w, lane)

    return kernel


def step(state, height, compaction, hz, parts=None, uneven=None):
    """Fly and land the soil in the air for one step, as the cutter does."""
    inputs = [state, height, compaction, parts, uneven, DX, 1 / hz, KG_PER_M, None]
    lanes = 256 if height.device.is_cuda else 1
    shape = {"dim": len(height), "block_dim": lanes, "device": height.device}
    wp.launch_tiled(_landing(), inputs=inputs, **shape)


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
    for _ in range(hz):
        step(state, height, compaction, hz)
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


def test_fast_spill_lands_where_it_meets_the_face_of_a_bank(device):
    bed = np.zeros((11, 11), np.float32)
    bed[6:] = 0.2
    _, delta, _ = land(device, bed, [(0.04, 0, 0.05, 1)], velocity=(8, 0, -0.1))
    i, j = np.indices(bed.shape)
    weights = np.maximum(0, 3 - np.hypot(i - 5.5, j - 5))
    np.testing.assert_allclose(delta, weights / (KG_PER_M * weights.sum()), atol=1e-7)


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


@pytest.mark.parametrize("first", [0, 10])
def test_spill_meets_the_rising_bed_before_the_next_step(device, first):
    from hma.world import flight
    from test_world_cutting import Bed

    @wp.kernel(module="unique")
    def release(state: flight.Flight, low: int):
        state.cursor[0] = low
        origin = wp.vec3d(0.05, 0.05, 0.0005)
        flight.emit(state, 0, 0, origin, wp.vec3d(0.0, 0.0, -1.0), wp.float64(1.0), wp.vec3())
        state.cursor[0] = 10 - low
        above = wp.vec3d(0.05, 0.05, 0.002)
        flight.emit(state, 0, 0, above, wp.vec3d(0.5, 0.0, -0.15), wp.float64(0.2), wp.vec3())

    bed = Bed(device, dx=DX, dt=1 / 256)
    air = bed.tool._flight
    wp.launch(release, 1, [air, first], device=device)
    bed.step(0, 1.0)
    bed.tool.check()
    assert air.airborne.numpy()[0] == 0
    assert air.live.numpy()[0] == 0
    assert air.required_work.numpy()[0] == 0
    heights = bed.h.numpy()[0].astype(float)
    assert heights[100, 100] > 0.002
    assert heights.sum() * KG_PER_M == pytest.approx(1.2, abs=1e-6)
    assert (heights**2).sum() * KG_PER_M * G / 2 < 0.5


def test_soil_the_bed_reaches_at_one_instant_lands_lowest_first_in_any_storage_order(device):
    """One heavy clump lifts the bed through three others, which then all touch at once."""
    from hma.world import flight

    packets = np.array(
        [[0, 0, 0.0005, 2], [0.01, 0, 0.004, 0.1], [0, 0.02, 0.003, 0.2], [-0.02, 0, 0.002, 0.3]]
    )
    beds = []
    for order in ([0, 1, 2, 3], [3, 2, 1, 0], [2, 0, 3, 1]):
        state = flight.allocate(1, 1 / 256, device)
        state.particles[0, :4].assign(packets[order])
        state.velocity[0, :4].fill_(wp.vec3d(0.0, 0.0, -2.0))
        state.live.fill_(4)
        state.airborne.fill_(packets[:, 3].sum())
        height = wp.zeros((1, 11, 11), dtype=float, device=device)
        step(state, height, wp.zeros_like(height), 256)
        assert state.error.numpy()[0] == state.live.numpy()[0] == 0
        beds.append(height.numpy()[0].astype(float))
        assert KG_PER_M * beds[-1].sum() == pytest.approx(2.6, abs=1e-6)
    np.testing.assert_array_equal(beds[1], beds[0])
    np.testing.assert_array_equal(beds[2], beds[0])


def test_clump_falls_into_the_low_half_of_a_wide_column(device):
    """A ridge in each column stands above the clump, which lies over the furrow beside it."""
    from hma.world import flight

    shape = np.where(np.arange(16) < 8, 0.1, -0.1)
    parts = np.zeros((1, 11, 11, 17), np.float32)
    parts[..., :16] = shape
    parts = wp.array(parts, device=device)
    uneven = wp.full(1, 0.1, dtype=float, device=device)
    height = wp.zeros((1, 11, 11), dtype=float, device=device)
    compaction = wp.zeros_like(height)
    state = flight.allocate(1, 1 / 256, device)
    state.particles[0, 0].assign(np.array([0.025, 0, 0.02, 0.5]))
    state.live.fill_(1)
    state.airborne.fill_(0.5)
    for _ in range(256):
        step(state, height, compaction, 256, parts, uneven)
        if not state.live.numpy()[0]:
            break
    assert state.error.numpy()[0] == state.live.numpy()[0] == 0
    assert state.required_work.numpy()[0] == 0
    fall = -state.velocity.numpy()[0, 0, 2]
    h, local = height.numpy()[0].astype(float), parts.numpy()[0].astype(float)
    assert fall == pytest.approx(np.sqrt(2 * G * 0.12), rel=0.001)
    assert h.sum() * KG_PER_M == pytest.approx(0.5, abs=1e-6)
    np.testing.assert_allclose(local[..., :16].mean(axis=2), h, atol=1e-7)
    np.testing.assert_allclose(local[..., 16], h, atol=1e-7)
    gain = (local[..., :16] ** 2 - shape**2).sum() * KG_PER_M / 16 * G / 2
    assert gain <= 0.5 * G * 0.02
    assert uneven.numpy()[0] >= (local[..., :16] - local[..., 16:]).max()


def test_distant_airborne_spill_cannot_change_a_pour(device):
    from hma.world import flight
    from test_world_cutting import Bed

    @wp.kernel(module="unique")
    def release(state: flight.Flight):
        w = wp.tid()
        v = wp.vec3d(0.0, 0.0, -2.0)
        first = wp.vec3d(0.0125, 0.0125, 0.0075)
        second = wp.vec3d(0.1125, 0.0125, 0.0082)
        flight.emit(state, w, 2, first, v, wp.float64(0.35), wp.vec3())
        flight.emit(state, w, 3, second, v, wp.float64(0.35), wp.vec3())
        if w == 1:
            far = wp.vec3d(1.0, 0.0, 0.5)
            flight.emit(state, w, 0, far, v, wp.float64(0.2), wp.vec3())

    dt = 1 / 256
    bed = Bed(device, count=2, dx=0.025, dt=dt)
    air = bed.tool._flight
    wp.launch(release, 2, [air], device=device)
    bed.step(0, 1.0)
    bed.tool.check()
    np.testing.assert_array_equal(bed.h.numpy()[0], bed.h.numpy()[1])
    np.testing.assert_array_equal(air.live.numpy(), [0, 1])
    assert air.particles.numpy()[1, 0, 2] == pytest.approx(0.5 - 2 * dt - G * dt**2 / 2)
    assert air.velocity.numpy()[1, 0, 2] == pytest.approx(-2 - G * dt)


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


@pytest.mark.parametrize("yaw", [0, 180])
@pytest.mark.parametrize("depth", [0.100, 0.102])
def test_dragging_through_a_shallow_groove_pays_for_stacked_side_spill(device, yaw, depth):
    from test_world_cutting import Bed

    bed = Bed(device, dx=DX, dt=1 / 256)
    y = (np.arange(200) + 0.5) * DX - 10
    soil = np.broadcast_to(0.1 * np.minimum(abs(y), 1), bed.h.shape).astype(np.float32)
    bed.h.assign(soil)
    speed = 0.2 if yaw else -0.2
    bed.step(0, -depth, pitch=100, yaw=yaw)
    paid = late = 0.0
    for i in range(1, 33):
        bed.step(-0.2 * i / 256, -depth, pitch=100, yaw=yaw, velocity=(speed, 0, 0))
        bed.tool.check()
        launch = bed.tool._flight.launch.numpy()[0]
        paid += launch["spill_work"]
        late += launch["late_work"]
        assert bed.tool._flight.required_work.numpy()[0] < 1e-6
    assert paid > 0
    if depth == 0.102:
        assert late > 0
    mass = KG_PER_M * (bed.h.numpy().astype(float) - soil).sum()
    assert mass + bed.tool.airborne.numpy()[0] == pytest.approx(0, abs=0.001)


def pressed(device, clumps, *, away=(0, 0, 0), speed=0.2, drift=None, fresh=None):
    """Land (slot, z, mass) side spill in one step beside a bucket moving at `speed`."""
    from hma.world import cutting, flight

    state = flight.allocate(1, 1 / 256, device)
    side = np.array([0, 0.485, 0])
    particles, velocity = state.particles.numpy(), state.velocity.numpy()
    for slot, z, mass in clumps:
        lane = slot % flight.STREAMS
        particles[0, slot] = [0, side[1] * (2 * min(lane, 1) - 1), z, mass]
        velocity[0, slot, 0] = speed if drift is None else drift
    state.particles.assign(particles)
    state.velocity.assign(velocity)
    state.live.fill_(len(clumps))
    state.airborne.fill_(particles[0, :, 3].sum())
    launch = flight.Launch()
    launch.cutter = wp.vec3d(*away)
    launch.side = wp.vec3d(*side)
    launch.speed = wp.vec3d(speed, 0, 0)
    launch.spill_end = 0 if fresh is None else fresh + 2
    state.launch.fill_(launch)
    height = wp.zeros((1, 21, 21), dtype=float, device=device)
    step(state, height, wp.zeros_like(height), 256)
    paid = state.launch.numpy()["spill_work"][0]
    pose = wp.zeros((1, 2), dtype=wp.transform, device=device)
    pose.fill_(wp.transform_identity())
    twist = wp.array([[[0] * 6, [0, 0, 0, speed, 0, 0]]], dtype=wp.spatial_vector, device=device)
    wrench = wp.zeros_like(twist)

    @wp.kernel(module="unique")
    def charge(
        state: flight.Flight,
        pose: wp.array2d(dtype=wp.transform),
        velocity: wp.array2d(dtype=wp.spatial_vector),
        wrench: wp.array2d(dtype=wp.spatial_vector),
    ):
        cutting._spill_work(state, pose, velocity, wrench, 1.0 / 256.0, wp.tid())

    wp.launch(charge, 1, [state, pose, twist, wrench], device=device)
    bed = height.numpy()[0].astype(float)
    return state, bed, paid, wrench.numpy()[0, 1, 3]


@pytest.mark.parametrize("lane", [0, 1])
def test_spill_stacked_on_an_earlier_clump_pushes_back_on_the_bucket_once(device, lane):
    state, _, paid, force = pressed(device, [(lane, 0, 1)])
    assert state.error.numpy()[0] == paid == force == 0
    state, bed, paid, force = pressed(device, [(lane, 0, 1), (10 + lane, 0, 1)])
    assert state.error.numpy()[0] == state.live.numpy()[0] == state.airborne.numpy()[0] == 0
    assert KG_PER_M * bed.sum() == pytest.approx(2, abs=1e-6)
    gain = 0.5 * G * KG_PER_M * (bed**2).sum()
    assert paid > gain - 0.2**2 > 0
    assert force * 0.2 / 256 == pytest.approx(-paid, rel=1e-5)
    assert state.required_work.numpy()[0] == pytest.approx(0, abs=1e-12)


def test_same_step_spill_leaves_the_allowance_of_later_landings_alone(device):
    late_first = pressed(device, [(0, -1e-3, 1), (11, -1e-3, 1)], speed=0.08, fresh=10)
    late_last = pressed(device, [(1, -1e-3, 1), (7670, -1e-3, 1)], speed=0.08, fresh=0)
    for state, bed, paid, _ in (late_first, late_last):
        assert state.error.numpy()[0] == state.live.numpy()[0] == 0
        assert KG_PER_M * bed.sum() == pytest.approx(2, abs=1e-6)
        late = state.launch.numpy()["late_work"][0]
        assert 0 < late < 4 * 0.08**2 < paid
    assert late_first[2] == pytest.approx(late_last[2], rel=1e-6)
    state, *_ = pressed(device, [(0, -1e-3, 1), (1, -1e-3, 1)], speed=0.08)
    assert state.error.numpy()[0] == 4


@pytest.mark.parametrize(
    "slot, change",
    [
        (2, {}),
        (0, dict(away=(0.02, 0, 0))),
        (0, dict(away=(0, 0, 0.02))),
        (0, dict(speed=-0.2, drift=0.2)),
        (0, dict(speed=-0.2, drift=0.0)),
        (0, dict(speed=0.02)),
    ],
    ids=["pour", "left behind", "lifted", "reversed", "retreat", "almost still"],
)
def test_bucket_cannot_pay_for_soil_it_no_longer_carries_along(device, slot, change):
    state, bed, paid, force = pressed(device, [(slot, -0.003, 1)], **change)
    assert state.error.numpy()[0] == 4
    assert paid == force == 0
    np.testing.assert_array_equal(bed, 0)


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
