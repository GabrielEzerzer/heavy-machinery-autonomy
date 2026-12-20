"""Prescribed lip motions on one flat, nominal-density material."""

import os

import numpy as np
import pytest

wp = pytest.importorskip("warp")


@pytest.fixture(params=["cpu", "cuda:0"] if os.environ.get("HMA_TEST_CUDA") == "1" else ["cpu"])
def device(request):
    return request.param


class Bed:
    def __init__(self, device, count=1, dx=0.05, dt=0.025):
        from hma.world.cutting import Cutting

        self.dx = dx
        self.tool = Cutting(count, dx, dt, device)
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

    def step(self, x, z, pitch=135, velocity=(0, 0, 0), omega=(0, 0, 0), yaw=0):
        a = np.radians(90 + np.asarray(pitch))
        heading = np.radians(yaw)
        pose = np.zeros((*self.pose.shape, 7), np.float32)
        reach = x - 1.23 * np.sin(a)
        pose[:, 1, 0] = reach * np.cos(heading)
        pose[:, 1, 1] = reach * np.sin(heading)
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
        inventory = self.tool.inventory.numpy().copy()
        assert np.all(inventory >= 0)
        np.testing.assert_allclose(inventory[:, 0], inventory[:, 1:].sum(axis=1), atol=1e-8)
        ground = self.h.numpy().astype(float) + self.c.numpy()
        mass = ground.sum(axis=(1, 2)) * (1600 * self.dx**2)
        np.testing.assert_allclose(mass + inventory[:, 1], 0, atol=0.001)
        return inventory


@pytest.mark.parametrize("depth", [0.0, 0.1, 0.4])
def test_passive_pressure_and_wrist_work(device, depth):
    bed = Bed(device)
    velocity = np.array([-0.6, 0.8, -0.5])
    bed.step(0, -depth, velocity=velocity)
    pressure = 1600 * 9.81 * depth * (1 + 0.5) / (1 - 0.5)
    drag = 0.85 * depth * pressure / 2
    force = np.array([0.6 * drag, -0.8 * drag, 0.020 * 0.85 * pressure])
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
    assert 0 < bed.check_mass()[0, 1] < 720
    for _ in range(40):
        bed.step(-3, 2, pitch=90)
    np.testing.assert_allclose(bed.check_mass()[0], [1020, 0, 300, 720], atol=0.001)
    np.testing.assert_array_equal(bed.f.numpy()[0, 1], 0)
    pile = bed.h.numpy()[0, :180]
    assert np.count_nonzero(pile > 0) > 800
    assert 0.48 < pile.max() < 0.53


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
    yaw = np.array([0, 30, 45, 90])
    heading = np.radians(yaw)
    v = np.column_stack((-np.cos(heading), -np.sin(heading), np.zeros_like(yaw)))
    errors = []
    for dx in (0.05, 0.025):
        bed = Bed(device, count=4, dx=dx)
        for x in np.linspace(1, 0, 41):
            bed.step(x, -0.2, velocity=v, yaw=yaw)
        load = bed.check_mass()[:, 1]
        np.testing.assert_allclose(load[[0, 3]], 272, atol=0.001)
        errors.append(np.max(np.abs(load / 272 - 1)))
        bed.step(0, 2, yaw=yaw)
        bed.step(0, 2, pitch=120, yaw=yaw)
        np.testing.assert_array_equal(bed.check_mass()[:, 1], load)
        bed.step(0, 2, pitch=119, yaw=yaw)
        assert np.all(bed.check_mass()[:, 1] < load)
    assert errors[1] < 0.03 and errors[1] < errors[0] < 0.07
