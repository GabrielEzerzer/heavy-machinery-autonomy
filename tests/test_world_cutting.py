"""Prescribed lip motions on flat and previously worked beds."""

from dataclasses import replace

import numpy as np
import pytest

from hma.world.material import SAND, SOILS

wp = pytest.importorskip("warp")


class Bed:
    def __init__(self, device, count=1, dx=0.05, dt=0.025, soil=SAND):
        from hma.world.cutting import Cutting

        self.dx = dx
        self.tool = Cutting(count, dx, dt, device, soil)
        self.density = soil.density
        n = round(20 / dx)
        self.h = wp.zeros((count, n, n), dtype=float, device=device)
        self.c = wp.zeros_like(self.h)
        self.pose = wp.zeros((count, 2), dtype=wp.transform, device=device)
        self.v = wp.zeros((count, 2), dtype=wp.spatial_vector, device=device)
        self.f = wp.zeros_like(self.v)
        self.graph = None
        if self.tool.device.is_cuda:
            with wp.ScopedCapture(device=device) as capture:
                self.tool.apply(self.h, self.c, self.pose, self.v, self.f)
            self.graph = capture.graph

    def step(self, x, z, pitch=135, velocity=(0, 0, 0), omega=(0, 0, 0), yaw=0, side=0):
        a = np.radians(90 + np.asarray(pitch))
        heading = np.radians(yaw)
        pose = np.zeros((*self.pose.shape, 7), np.float32)
        reach = x - 1.23 * np.sin(a)
        pose[:, 1, 0] = reach * np.cos(heading) - side * np.sin(heading)
        pose[:, 1, 1] = reach * np.sin(heading) + side * np.cos(heading)
        pose[:, 1, 2] = z - 1.23 * np.cos(a)
        s, c = np.sin(heading / 2), np.cos(heading / 2)
        pose[:, 1, 3] = -s * np.sin(a / 2)
        pose[:, 1, 4] = c * np.sin(a / 2)
        pose[:, 1, 5] = s * np.cos(a / 2)
        pose[:, 1, 6] = c * np.cos(a / 2)
        twist = np.zeros((*self.v.shape, 6), np.float32)
        twist[:, 1, :3] = omega
        twist[:, 1, 3:] = velocity
        self.pose.assign(pose)
        self.v.assign(twist)
        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.tool.apply(self.h, self.c, self.pose, self.v, self.f)

    def check_mass(self):
        self.tool.check()
        inventory = self.tool.inventory.numpy().copy()
        assert np.all(inventory >= 0)
        np.testing.assert_allclose(inventory[:, 0], inventory[:, 1:].sum(axis=1), atol=1e-8)
        airborne = self.tool.airborne.numpy()
        packets = self.tool.particles.numpy()
        assert np.isfinite(packets).all() and np.all(packets[:, :, 3] >= 0)
        np.testing.assert_allclose(packets[:, :, 3].sum(axis=1), airborne, atol=1e-8)
        np.testing.assert_array_equal(packets[packets[:, :, 3] == 0], 0)
        ground = self.h.numpy().astype(float) + self.c.numpy()
        mass = ground.sum(axis=(1, 2)) * (self.density * self.dx**2)
        np.testing.assert_allclose(mass + inventory[:, 1] + airborne, 0, atol=0.001)
        return inventory


@pytest.mark.parametrize(
    "dx,speed,jitter",
    [(0.05, 0.05, 0.0), (0.05, 0.05, 1e-6), (0.025, 0.01, 1e-6), (0.05, 0.0512, 5e-6)],
)
def test_short_pulls_separated_by_holds(device, dx, speed, jitter):
    bed = Bed(device, dx=dx, dt=1 / 256)
    bed.step(0, -0.1, pitch=125)
    for i in range(1, round(0.05 * 256 / speed) + 1):
        x = -speed * i / 256
        bed.step(x, -0.1, pitch=125, velocity=(-speed, 0, 0))
        if i % 8 == 0:
            for j in range(8):
                bed.step(x + (-1) ** j * jitter, -0.1, pitch=125)
    assert bed.tool.inventory.numpy()[0, 1] == pytest.approx(0.85 * 0.05 * 0.1 * 1600, abs=0.001)
    bed.check_mass()


@pytest.mark.parametrize("retrace,side", [(1e-5, 0), (0, 5e-6)])
def test_short_pulls_with_reversals_pay_for_the_whole_cut(device, retrace, side):
    bed = Bed(device, dt=1 / 256)
    bed.step(0, -0.1, pitch=125)
    x = work = 0.0
    angle = np.radians(125)
    rise = 0.68 * np.sin(angle) + 0.4 * np.cos(angle) - 0.05
    for _ in range(250):
        for step, offset, dy in ((0.0002 + retrace, side, side), (-retrace, 0, -side)):
            x -= step
            bed.step(x, -0.1, pitch=125, side=offset, velocity=(-step * 256, dy * 256, 0))
            paid = -float(bed.f.numpy()[0, 1] @ bed.v.numpy()[0, 1]) / 256
            assert paid >= 0
            work += paid
            assert work >= bed.tool.inventory.numpy()[0, 1] * 9.81 * rise - 1e-5
    np.testing.assert_allclose(bed.check_mass()[0], [6.8, 6.8, 0, 0], atol=0.001)


def test_short_reversal_before_a_longer_draw_preserves_pending_soil(device):
    bed = Bed(device, count=2, dx=0.025, dt=1 / 256)
    bed.step(0, -0.1, pitch=125)
    x = np.zeros(2)
    for _ in range(40):
        for distance in (0.0005, -0.0001, 0.002):
            step = np.array([0.0008, distance])
            x -= step
            velocity = np.zeros((2, 3))
            velocity[:, 0] = -step * 256
            bed.step(x, -0.1, pitch=125, velocity=velocity)
    steady, reversing = bed.check_mass()
    assert steady[0] > 12
    np.testing.assert_allclose(reversing, steady, atol=0.001)


def test_reversing_curl_sweeps_the_same_soil_as_a_continuous_curl(device):
    bed = Bed(device, count=2, dt=1 / 256)
    bed.step(0, -0.1, pitch=125)
    initial = np.radians(215)
    angle = np.zeros(2)
    for _ in range(250):
        for step in (np.array([0.0002, 0.0003]), np.array([0.0, -0.0001])):
            angle += step
            x = 1.23 * (np.sin(initial + angle) - np.sin(initial))
            z = -0.1 + 1.23 * (np.cos(initial + angle) - np.cos(initial))
            omega = np.zeros((2, 3))
            omega[:, 1] = step * 256
            bed.step(x, z, pitch=125 + np.degrees(angle), omega=omega)
    steady, reversing = bed.check_mass()
    assert steady[1] > 5
    np.testing.assert_allclose(reversing, steady, atol=0.001)


@pytest.mark.parametrize("depth", [0.0, 0.1, 0.4])
def test_passive_pressure_and_wrist_work(device, depth):
    bed = Bed(device)
    velocity = np.array([-0.6, 0.8, -0.5])
    bed.step(0, -depth, velocity=velocity)
    pressure = 1600 * 9.81 * depth * (1 + 0.5) / (1 - 0.5)
    drag = 0.85 * depth * pressure / 2
    force = np.array([drag, 0, 0])
    torque = np.cross(1.23 / np.sqrt(2) * np.array([-1, 0, -1]), force)
    np.testing.assert_allclose(bed.f.numpy()[0, 1], [*torque, *force], rtol=5e-6, atol=0.001)
    assert bed.f.numpy()[0, 1] @ bed.v.numpy()[0, 1] <= 0
    np.testing.assert_array_equal(bed.f.numpy()[0, 0], 0)
    bed.step(0, -depth, omega=(0, 1, 0))
    angular = bed.f.numpy()[0, 1]
    assert angular[1] == pytest.approx(-drag * 1.23 / np.sqrt(2), rel=1e-6, abs=0.002)
    assert angular[5] == 0
    bed.step(0, -depth)
    assert bed.f.numpy()[0, 1, 5] == pytest.approx(force[2], abs=0.001)
    np.testing.assert_array_equal(bed.check_mass(), 0)


def test_only_cross_lip_motion_meets_blade_resistance(device):
    bed = Bed(device)
    for vz in (-0.001, 0, 0.001):
        bed.step(0, -0.3, velocity=(0, 1, vz))
        np.testing.assert_array_equal(bed.f.numpy(), 0)
    bed.h.fill_(-2)
    bed.step(0, -2.2, velocity=(-1, 0, -1))
    np.testing.assert_array_equal(bed.f.numpy(), 0)


@pytest.mark.parametrize("soil", [SAND, SOILS["dense-sand"], SOILS["clay"]])
def test_passive_pressure_on_compacted_and_loose_soil(device, soil):
    bed = Bed(device, count=2, soil=soil)
    bed.h[1].fill_(-0.05)
    bed.c[1].fill_(0.05)
    bed.step(0, [-0.2, -0.25], velocity=[[-1, 0, 0], [1, 0, 0]])
    weight = 0.1 * soil.passive * soil.density * 9.81
    loose = weight + 2 * soil.cohesion * np.sqrt(soil.passive)
    harder = (weight + soil.yield_pressure + 0.025 * soil.hardening) * 0.05 / 1.95
    force = 0.85 * 0.2 * np.array([loose, -loose - harder])
    np.testing.assert_allclose(bed.f.numpy()[:, 1, 3], force, rtol=5e-6)
    np.testing.assert_array_equal(bed.check_mass(), 0)


def test_backward_lift_displaces_without_filling(device):
    bed = Bed(device)
    bed.step(0, -0.3)
    bed.step(0.1, -0.1, velocity=(1, 0, 2))
    cut, carried, spill, _ = bed.check_mass()[0]
    assert cut == spill > 0
    assert carried == 0


def test_adhesion_delays_flow_without_trapping_inverted_load(device):
    clay = SOILS["clay"]
    dumped = []
    for soil in (clay, replace(clay, adhesion=0), replace(clay, cohesion=0, adhesion=0)):
        bed = Bed(device, soil=soil)
        bed.step(2, -0.3)
        for x in np.linspace(2, 0, 81)[1:]:
            bed.step(x, -0.3, velocity=(-1, 0, 0))
        bed.step(0, 2)
        assert bed.check_mass()[0, 1] == pytest.approx(soil.capacity)
        bed.step(0, 2, pitch=115)
        dumped.append(bed.check_mass()[0, 3])
        for _ in range(24):
            bed.step(0, 2, pitch=-10)
        assert bed.check_mass()[0, 3] == pytest.approx(soil.capacity)
    assert dumped[0] == 0 < dumped[1] < dumped[2]


def test_suspended_load_changes_wrench_but_not_resistance(device):
    from hma.world.terrain import _resistance

    bed = Bed(device, count=2)
    bed.tool.inventory.assign(np.array([[0.0] * 4, [50.0, 50.0, 0.0, 0.0]]))
    bed.step(0, 2)
    before = bed.f.numpy().copy()
    np.testing.assert_allclose(before[:, 1, 5], [0, -490.5])
    resistance = wp.zeros(2, dtype=float, device=device)
    wp.launch(_resistance, 2, [bed.f, bed.tool.inventory, resistance], device=device)
    np.testing.assert_array_equal(resistance.numpy(), 0)
    np.testing.assert_array_equal(bed.f.numpy(), before)


def test_buried_outlet_holds_until_clear(device):
    bed = Bed(device)
    bed.tool.inventory.assign(np.array([[120.0, 120, 0, 0]]))
    bed.step(0, -0.08, pitch=90)
    assert bed.tool.inventory.numpy()[0, 1] == 120
    bed.step(0, 0.08, pitch=90)
    assert bed.tool.inventory.numpy()[0, 1] < 120


@pytest.mark.parametrize("offset", [-0.4125, 0.1375, 0.4125])
def test_single_high_column_across_opening_blocks_the_whole_pour(device, offset):
    bed = Bed(device, dx=0.025, dt=1 / 256)
    bed.tool.inventory.assign(np.array([[120.0, 120, 0, 0]]))
    ground = np.zeros(bed.h.shape, dtype=np.float32)
    mid = ground.shape[1] // 2
    ground[0, mid, mid + int(np.floor(offset / bed.dx))] = 0.11
    bed.h.assign(ground)
    bed.step(0.01, 0.1, pitch=90)
    bed.tool.check()
    assert bed.tool.inventory.numpy()[0, 1] == 120
    assert bed.tool.airborne.numpy()[0] == 0
    bed.step(0.01, 0.12, pitch=90)
    bed.tool.check()
    assert bed.tool.airborne.numpy()[0] > 0


def test_partial_clay_load_resists_sliding_more_than_full_load(device):
    clay = SOILS["clay"]
    bed = Bed(device, count=2, soil=clay)
    masses = np.array([clay.capacity, 0.125 * clay.capacity])
    bed.tool.inventory.assign(np.column_stack((masses, masses, np.zeros((2, 2)))))
    bed.step(0, 2, pitch=110)
    assert bed.tool.inventory.numpy()[0, 3] > 0
    assert bed.tool.inventory.numpy()[1, 3] == 0


def test_cut_work_includes_lifting_soil_from_mid_depth(device):
    bed = Bed(device, count=3, dx=0.1, dt=1 / 256)
    pitch = np.array([125, 133, 137])
    depth = np.array([0.05, 0.1, 0.2])
    speed = np.array([1, 0.5, 1.5])
    velocity = np.zeros((3, 3))
    velocity[:, 0] = -speed
    bed.step(speed, -depth, pitch=pitch)
    force = []
    for t in np.arange(1, 257) / 256:
        bed.step((1 - t) * speed, -depth, pitch=pitch, velocity=velocity)
        force.append(bed.f.numpy()[:, 1, 3].copy())
    mass = bed.check_mass()[:, 1]
    np.testing.assert_allclose(mass, 1600 * 0.85 * depth * speed, atol=0.001)
    angle = np.radians(pitch)
    lift = 0.68 * np.sin(angle) + 0.4 * np.cos(angle) - 0.5 * depth
    passive = 0.5 * 0.85 * 3 * 1600 * 9.81 * depth**2
    work = np.mean(force, axis=0, dtype=float) * speed
    assert work[0] >= 201.85
    np.testing.assert_allclose(work - passive * speed, mass * 9.81 * lift, rtol=2e-5)
    np.testing.assert_allclose(np.max(force, axis=0) * speed, work, rtol=2e-5)


def test_short_cut_ending_at_drop_pays_for_lift(device):
    bed = Bed(device, dx=0.1, dt=1 / 256)
    ground = bed.h.numpy().copy()
    ground[:, :100] = -0.05
    bed.h.assign(ground)
    bed.step(0.1, -0.05, pitch=125)
    work = 0.0
    for x in np.linspace(0.1, 0, 65)[1:]:
        bed.step(x, -0.05, pitch=125, velocity=(-0.4, 0, 0))
        work += bed.f.numpy()[0, 1, 3] * 0.4 / 256
    bed.tool.check()
    assert bed.tool.inventory.numpy()[0, 1] == pytest.approx(6.8)
    assert work >= 20.185


@pytest.mark.parametrize(
    ("dx", "depth", "expected"),
    [(0.025, 0.05, 1.625), (0.025, 0.1, 3.25), (0.05, 0.1, 3.25), (0.1, 0.1, 3.0)],
)
def test_offset_retrace_pays_for_new_edge(device, dx, depth, expected):
    bed = Bed(device, dx=dx, dt=1 / 256)
    for x in np.linspace(1.25, 0, 321):
        bed.step(x, -depth, pitch=125, velocity=(-1, 0, 0))
    before = bed.check_mass()[0, 1]
    bed.step(0, 1, pitch=125)
    bed.step(1.25, 1, pitch=125, side=0.02)
    bed.step(1.25, -depth, pitch=125, side=0.02)
    angle = np.radians(125)
    rise = 0.68 * np.sin(angle) + 0.4 * np.cos(angle) - depth / 2
    work = 0.0
    for x in np.linspace(1.25, 0.25, 257)[1:]:
        bed.step(x, -depth, pitch=125, side=0.02, velocity=(-1, 0, 0))
        work += float(bed.f.numpy()[0, 1, 3]) / 256
        captured = bed.tool.inventory.numpy()[0, 1] - before
        assert work >= captured * 9.81 * rise - 1e-5
    assert bed.check_mass()[0, 1] - before == pytest.approx(expected, abs=1e-4)


def test_cut_work_includes_narrow_ridge(device):
    bed = Bed(device, dx=0.025, dt=1 / 256)
    ridge = -np.minimum(0.06, 0.014 * np.abs(np.arange(800) - 403))
    bed.h.assign(np.broadcast_to(ridge, bed.h.shape).astype(np.float32))
    bed.step(0.25, -0.006, pitch=121, side=0.0125)
    work = 0.0
    for x in np.linspace(0.25, 0, 129)[1:]:
        bed.step(x, -0.006, pitch=121, side=0.0125, velocity=(-0.5, 0, 0))
        work += float(bed.f.numpy()[0, 1, 3]) * 0.5 / 256
    bed.tool.check()
    captured = bed.tool.inventory.numpy()[0, 1]
    assert captured == pytest.approx(0.06, abs=1e-5)
    angle = np.radians(121)
    rise = 0.68 * np.sin(angle) + 0.4 * np.cos(angle) - 0.003
    assert work >= captured * 9.81 * rise - 1e-5


def test_reverse_scrape_pays_for_spill_before_launch(device):
    bed = Bed(device, dx=0.05, dt=1 / 512)
    bed.step(0, -0.005, pitch=90)
    work = 0.0
    for step in range(1, 513):
        bed.step(step * 0.0125 / 512, -0.005, pitch=90, velocity=(0.0125, 0, 0))
        force = -float(bed.f.numpy()[0, 1, 3])
        assert 0 < force < 12
        work += force * 0.0125 / 512
        spill = bed.tool.inventory.numpy()[0, 2]
        assert work >= spill * 9.81 * (0.16 - 0.0025) - 1e-5
    assert bed.check_mass()[0, 2] == pytest.approx(0.085, abs=1e-5)


def test_compacted_cut_charges_retained_and_overflow_at_their_own_heights(device):
    bed = Bed(device, count=3, dx=0.025)
    bed.h.fill_(-0.05)
    bed.c.fill_(0.05)
    initial = np.array([0.0, 719.0, 720.0])
    inventory = np.zeros((3, 4))
    inventory[:, :2] = initial[:, None]
    bed.tool.inventory.assign(inventory)
    bed.step(0.025, -0.10, pitch=125)
    bed.step(0, -0.10, pitch=125, velocity=(-1, 0, 0))
    bed.tool.check()
    cut = 0.025 * 0.85 * 0.05 * 1600 * 2 / 1.95
    kept = np.minimum(cut, 720 - initial)
    spill = cut - kept
    np.testing.assert_allclose(bed.tool.inventory.numpy()[:, 1], initial + kept, atol=1e-5)
    np.testing.assert_allclose(bed.tool.inventory.numpy()[:, 2], spill, atol=1e-5)
    pressure = 0.025 * 3 * 1600 * 9.81 * 2 / 1.95 + (15696 + 0.025 * 1.5e6) * 0.05 / 1.95
    passive = 0.025 * 0.85 * 0.05 * pressure
    angle = np.radians(125)
    load_z = 0.68 * np.sin(angle) + 0.4 * np.cos(angle) - 0.025
    spill_z = 0.16 * np.sin(angle) + 0.05 * np.cos(angle) - 0.025
    work = bed.f.numpy()[:, 1, 3] * 0.025
    np.testing.assert_allclose(work - passive, 9.81 * (kept * load_z + spill * spill_z), rtol=2e-5)


def test_inverted_bucket_empties_through_open_face(device):
    bed = Bed(device)
    bed.step(3, -0.3)
    for x in np.linspace(3, 1, 81)[1:]:
        bed.step(x, -0.3, velocity=(-1, 0, 0))
    bed.step(1, 2)
    assert bed.check_mass()[0, 1] == pytest.approx(720)
    for _ in range(24):
        bed.step(1, 2, pitch=-10)
    assert bed.check_mass()[0, 1] == 0


def test_side_offset_and_diagonal_retrace(device):
    bed = Bed(device, count=3, dx=0.1)
    side = np.array([0.0249, 0.0251, 0.0])
    yaw = np.array([0, 0, 45])
    direction = np.column_stack((np.cos(np.radians(yaw)), np.sin(np.radians(yaw)), np.zeros(3)))
    for x in np.linspace(1.5, 0, 61):
        bed.step(x, -0.2, yaw=yaw, side=side, velocity=-direction)
    first = bed.check_mass()
    np.testing.assert_allclose(first[:, 1], 408, rtol=0.01)
    np.testing.assert_allclose(first[:2, 1], 408, atol=0.001)
    for x in np.linspace(0, 1.5, 61):
        bed.step(x, -0.2, yaw=yaw, side=side, velocity=direction)
    np.testing.assert_allclose(bed.check_mass(), first, atol=0.001)


def test_partial_cell_refill_and_reset(device):
    bed = Bed(device, count=2, dx=0.1)
    bed.step(0.05, -0.2)
    bed.step(0, -0.2)
    np.testing.assert_allclose(bed.check_mass()[:, 1], 13.6, atol=0.001)
    bed.step(0, 1)
    bed.step(0.05, 1)
    detail = bed.tool._bed.detail
    previous = detail.numpy()[1].copy()
    assert np.any(previous)
    bed.tool.reset(np.array([True, False]))
    assert not np.any(detail.numpy()[0])
    np.testing.assert_array_equal(detail.numpy()[1], previous)
    bed.h[0].zero_()
    bed.step(0.05, -0.2)
    h = bed.h.numpy().copy()
    h[1, 100, 96:104] += 0.05
    bed.h.assign(h)
    bed.step(0, -0.2)
    bed.tool.check()
    np.testing.assert_allclose(bed.tool.inventory.numpy()[:, 1], [13.6, 16.8], atol=0.001)
    np.testing.assert_allclose(bed.h.numpy()[1, 100, 96:104], -0.075, atol=1e-6)


def test_second_pass_compaction_and_bottom(device):
    bed = Bed(device, dt=0.5)
    bed.h.fill_(-0.05)
    bed.c.fill_(0.05)
    for depth in (0.4, 0.4, 2.2):
        bed.step(1, 0.5)
        bed.step(1, -depth)
        bed.step(0.5, -depth, velocity=(-1, 0, 0))
        expected = 0.85 * 0.5 * (min(depth, 2) - 0.05) * 2 / 1.95 * 1600
        load = min(expected, 720)
        np.testing.assert_allclose(
            bed.check_mass()[0], [expected, load, expected - load, 0], atol=0.001
        )
        assert np.min(bed.h.numpy()) >= -2
        assert np.min(bed.c.numpy()) >= 0
        bed.step(0.5, 0.5)


def test_fill_overflow_curl_weight_and_dump(device):
    bed = Bed(device)
    for x in np.linspace(3, 0, 121):
        bed.step(x, -0.25, velocity=(-1, 0, 0))
    np.testing.assert_allclose(bed.check_mass()[0], [1020, 720, 300, 0], atol=0.001)
    passive = 0.5 * 0.85 * 3 * 1600 * 9.81 * 0.25**2
    extra = bed.tool._flight.launch.numpy()["spill_work"][0]
    assert extra > 0
    assert bed.f.numpy()[0, 1, 3] == pytest.approx(passive + extra / bed.tool.dt, rel=5e-6)
    grid = bed.h.numpy()[0]
    assert np.max(grid[:, :190]) > 0.01 and np.max(grid[:, 210:]) > 0.01
    assert np.max(grid[:, 192:208]) == 0
    bed.step(0, 2)
    bed.step(-3, 2, pitch=165)
    np.testing.assert_allclose(bed.check_mass()[0], [1020, 720, 300, 0], atol=0.001)
    load = 720 * 9.81
    arm = -0.4 * np.cos(np.radians(255)) + 0.55 * np.sin(np.radians(255))
    np.testing.assert_allclose(bed.f.numpy()[0, 1], [0, arm * load, 0, 0, 0, -load], atol=0.002)
    bed.step(-3, 2, pitch=90)
    np.testing.assert_array_equal(bed.h.numpy()[0, :180], 0)
    _, carried, _, released = bed.check_mass()[0]
    assert 0 < carried < 720
    assert bed.tool.airborne.numpy()[0] == pytest.approx(released)
    for _ in range(40):
        bed.step(-3, 2, pitch=90)
    np.testing.assert_allclose(bed.check_mass()[0], [1020, 0, 300, 720], atol=0.001)
    np.testing.assert_array_equal(bed.f.numpy()[0, 1], 0)
    pile = bed.h.numpy()[0, :180]
    assert bed.tool.airborne.numpy()[0] == 0
    assert pile.sum(dtype=float) * 1600 * bed.dx**2 == pytest.approx(720)
    assert np.count_nonzero(pile > 0) > 100
    np.testing.assert_allclose(pile, pile[:, ::-1], atol=2e-5)


@pytest.mark.parametrize(("dx", "dt"), [(0.05, 0.025), (0.05, 0.0125), (0.025, 0.0125)])
def test_ramp_and_stationary_edge(device, dx, dt):
    bed = Bed(device, dx=dx, dt=dt)
    for t in np.linspace(0, 1, round(1 / dt) + 1):
        bed.step(1 - t, -0.1 - 0.2 * t, velocity=(-1, 0, -0.2))
    before = bed.check_mass()
    np.testing.assert_allclose(before[0], [272, 272, 0, 0], atol=0.001)
    for _ in range(10):
        bed.step(0, -0.3)
    np.testing.assert_array_equal(bed.check_mass(), before)


def test_partial_reset_clears_sweep_and_preserves_neighbour(device):
    bed = Bed(device, count=2, dt=0.5)
    bed.step(0, -0.2)
    bed.step([0.5, -0.5], -0.2, velocity=[[1, 0, 0], [-1, 0, 0]])
    np.testing.assert_allclose(bed.check_mass(), [[136, 0, 136, 0], [136, 136, 0, 0]], atol=0.001)
    bed.tool.reset(np.array([True, False]))
    bed.h[0].zero_()
    bed.step([-1, -1], -0.2, velocity=(-1, 0, 0))
    np.testing.assert_allclose(bed.check_mass(), [[0, 0, 0, 0], [272, 272, 0, 0]], atol=0.001)
    bed.tool.reset(None)
    np.testing.assert_array_equal(bed.tool.inventory.numpy(), 0)


def test_slewed_cuts_converge_and_hold_until_tipped(device):
    yaw = np.arange(0, 91, 15)
    heading = np.radians(yaw)
    v = np.column_stack((-np.cos(heading), -np.sin(heading), np.zeros_like(yaw)))
    errors = []
    for dx in (0.1, 0.05, 0.025):
        bed = Bed(device, count=len(yaw), dx=dx)
        for x in np.linspace(1, 0, 41):
            bed.step(x, -0.2, velocity=v, yaw=yaw)
        load = bed.check_mass()[:, 1]
        drag = -(bed.f.numpy()[:, 1, 3:] * v).sum(axis=1)
        lift = (0.68 - 0.4) / np.sqrt(2) - 0.1
        expected = 0.85 * 0.2 * 1600 * 9.81 * (0.1 * 3 + lift)
        np.testing.assert_allclose(drag, expected, rtol=5e-6)
        np.testing.assert_allclose(load[[0, -1]], 272, atol=0.001)
        np.testing.assert_allclose(load, 272, rtol=0.005)
        errors.append(np.mean(np.abs(load / 272 - 1)))
        bed.step(0, 2, yaw=yaw)
        bed.step(0, 2, pitch=120, yaw=yaw)
        np.testing.assert_array_equal(bed.check_mass()[:, 1], load)
        bed.step(0, 2, pitch=119, yaw=yaw)
        assert np.all(bed.check_mass()[:, 1] < load)
    assert errors[2] < errors[1] < errors[0]


def small_load(bed):
    bed.step(5.1, -0.01)
    bed.step(5, -0.01, velocity=(-1, 0, 0))
    bed.step(5, 2)
    assert np.all(bed.check_mass()[:, 1] > 0)


@pytest.mark.parametrize(("dx", "dt"), [(0.1, 1 / 256), (0.05, 1 / 512)])
def test_stream_inherits_wrist_twist_and_lands_at_ballistic_range(device, dx, dt):
    bed = Bed(device, count=2, dx=dx, dt=dt)
    small_load(bed)
    bed.step(0, 2, pitch=90, velocity=(0.5, 0, 0.75), omega=[[0, 0.5, 1], [0, 0.5, -1]])
    inventory = bed.check_mass()
    assert np.all(inventory[:, 1] == 0)
    np.testing.assert_allclose(bed.tool.airborne.numpy(), inventory[:, 3])

    outlet = np.array([-0.4, 0, -0.68])
    speed = np.sqrt(2 * 9.81 * (0.68 - 0.4 * np.tan(np.pi / 6)))
    vx, _, vz = speed * outlet / np.linalg.norm(outlet) + [0.5 - 1.23 * 0.5, 0, 0.75]
    duration = (vz + np.sqrt(vz**2 + 2 * 9.81 * 2)) / 9.81
    last = int(duration / dt)
    for _ in range(1, last):
        bed.step(3, 3)
    t = last * dt
    for w, sign in enumerate((1, -1)):
        packets = bed.tool.particles.numpy()[w]
        live = packets[packets[:, 3] > 0]
        span = live[:, 1]
        assert np.max(abs(span)) <= 0.425
        assert np.average(span**2, weights=live[:, 3]) == pytest.approx(0.85**2 / 12)
        np.testing.assert_allclose(live[:, 0], (vx - sign * span) * t, atol=1e-6)
        np.testing.assert_allclose(live[:, 2], 2 + vz * t - 0.5 * 9.81 * t**2, atol=1e-6)
    bed.check_mass()
    bed.step(3, 3)
    bed.check_mass()
    np.testing.assert_array_equal(bed.tool.airborne.numpy(), 0)
    pile = np.maximum(bed.h.numpy(), 0)
    np.testing.assert_allclose(pile[0], pile[1, :, ::-1], atol=1e-7)
    x = (np.arange(pile.shape[1]) + 0.5 - pile.shape[1] / 2) * dx
    assert np.average(x, weights=pile[0].sum(axis=1)) == pytest.approx(vx * duration, abs=0.01)


def test_lands_on_new_ridge_crossed_between_samples(device):
    bed = Bed(device, count=2)
    small_load(bed)
    bed.step(0, 2, pitch=90, velocity=(20, 0, 0))
    bed.check_mass()
    ridge = bed.h.numpy().copy()
    ridge[0, 213] = 2
    bed.h.assign(ridge)
    bed.step(0, 2)
    bed.tool.check()
    assert bed.tool.airborne.numpy()[0] == 0 < bed.tool.airborne.numpy()[1]
    change = bed.h.numpy() - ridge
    assert change[0, 213].max() > 0
    np.testing.assert_array_equal(change[1], 0)
    assert change.sum(dtype=float) * 1600 * bed.dx**2 == pytest.approx(
        bed.tool.inventory.numpy()[0, 3], abs=1e-5
    )


def test_upward_release_at_surface_is_in_flight(device):
    bed = Bed(device)
    small_load(bed)
    bed.step(0, 0, pitch=90, velocity=(0, 0, 4))
    released = bed.check_mass()[0, 3]
    assert bed.tool.airborne.numpy()[0] == pytest.approx(released)
    for _ in range(16):
        bed.step(0, 2)
    bed.check_mass()
    assert bed.tool.airborne.numpy()[0] == 0


def test_shallow_spill_in_flight_and_partial_reset(device):
    bed = Bed(device, count=2)
    bed.step(0, -0.05)
    bed.step(0.1, -0.05, velocity=(1, 0, 0))
    inventory = bed.check_mass()
    np.testing.assert_allclose(inventory[:, 2], 6.8, atol=1e-4)
    np.testing.assert_allclose(bed.tool.airborne.numpy(), inventory[:, 2])
    assert np.max(bed.h.numpy()) == 0
    before = bed.tool.particles.numpy()[1].copy()
    bed.tool.reset(np.array([True, False]))
    bed.h[0].zero_()
    bed.check_mass()
    np.testing.assert_array_equal(bed.tool.particles.numpy()[0], 0)
    np.testing.assert_array_equal(bed.tool.particles.numpy()[1], before)
    for _ in range(8):
        bed.step(0.1, -0.05)
    bed.check_mass()
    assert not bed.tool.airborne.numpy().any()
    assert not bed.h.numpy()[0].any()
    assert bed.h.numpy()[1].max() > 0
    spill = np.maximum(bed.h.numpy()[1], 0)
    np.testing.assert_allclose(spill, spill[:, ::-1], atol=1e-6)


@pytest.mark.parametrize("x", [-11, 9.9])
def test_no_clamped_deposit_beyond_boundary(device, x):
    bed = Bed(device)
    small_load(bed)
    with pytest.raises(RuntimeError, match="outside bed"):
        bed.step(x, 2, pitch=90, velocity=(10, 0, 0))
        bed.tool.check()
    assert bed.h.numpy().max() == 0
    bed.tool.reset(None)
    bed.tool.check()
    assert not bed.tool.particles.numpy().any()
    assert not bed.tool.airborne.numpy().any()


def test_outside_stream_prevents_partial_landing(device):
    bed = Bed(device)
    small_load(bed)
    ground = bed.h.numpy().copy()
    with pytest.raises(RuntimeError, match="outside bed"):
        bed.step(0, 0.01, pitch=90, side=9.9)
        bed.tool.check()
    np.testing.assert_array_equal(bed.h.numpy(), ground)


def test_invalid_input_and_packet_overflow_are_sticky(device):
    bed = Bed(device, dt=1)
    with pytest.raises(RuntimeError, match="invalid soil"):
        bed.step(0, 0, velocity=(np.nan, 0, 0))
        bed.tool.check()
    bed.tool.reset(None)
    bed.step(2, -0.25)
    bed.step(0, -0.25)
    bed.step(0, 100)
    with pytest.raises(RuntimeError, match="packet overflow"):
        for _ in range(4):
            bed.step(0, 100, pitch=119.5)
        bed.tool.check()
    with pytest.raises(RuntimeError, match="packet overflow"):
        bed.tool.check()


def test_packet_fault_isolated_until_selected_reset(device):
    bed = Bed(device, count=2)
    small_load(bed)
    bed.step(0, 2, pitch=90)
    packets = bed.tool.particles.numpy().copy()
    packets[1, packets[1, :, 3] > 0, 0] = np.nan
    bed.tool.particles.assign(packets)
    with pytest.raises(RuntimeError, match="World 1: invalid soil"):
        bed.step(0, 2)
        bed.tool.check()
    bed.tool.reset(np.array([True, False]))
    with pytest.raises(RuntimeError, match="World 1: invalid soil"):
        bed.tool.check()
    bed.tool.reset(np.array([False, True]))
    bed.tool.check()


def test_nonfinite_ground_under_lip_is_a_fault(device):
    bed = Bed(device)
    bed.h.fill_(np.nan)
    with pytest.raises(RuntimeError, match="invalid soil"):
        bed.step(0, -0.2, velocity=(-1, 0, 0))
        bed.tool.check()


def test_a_cut_the_bucket_keeps_spills_exactly_nothing(device):
    from hma.world.cutting import _share

    @wp.kernel
    def share(
        kg_per_m: wp.float64,
        cut: wp.array(dtype=wp.float64),
        kept: wp.array(dtype=wp.float64),
        room: wp.float64,
        out: wp.array(dtype=wp.vec3d),
    ):
        k = wp.tid()
        taken, captured, spill = _share(kg_per_m, cut[k], kept[k], room)
        out[k] = wp.vec3d(taken, captured, spill)

    def run(cut, kept, room):
        out = wp.empty(len(cut), dtype=wp.vec3d, device=device)
        cut, kept = (wp.array(a, dtype=wp.float64, device=device) for a in (cut, kept))
        wp.launch(share, len(cut), [4.0625, cut, kept, room], [out], device=device)
        return out.numpy().T

    cut = np.random.default_rng(0).uniform(1e-6, 0.1, 10_000)
    taken, captured, spill = run(cut, cut, 400.0)
    np.testing.assert_array_equal(captured, taken)
    np.testing.assert_array_equal(spill, 0)
    for kept, room in ((cut / 2, 400.0), (cut * 0, 400.0), (cut, 1e-6)):
        taken, captured, spill = run(cut, kept, room)
        assert np.all(spill > 0)
        np.testing.assert_allclose(captured + spill, taken, rtol=1e-12)
