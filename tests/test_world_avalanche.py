"""Dry soil on isolated patches of the column bed."""

import os

import numpy as np
import pytest

from hma.world.material import SAND, SOILS

wp = pytest.importorskip("warp")


@pytest.fixture(params=["cpu", "cuda:0"] if os.getenv("HMA_TEST_CUDA") == "1" else ["cpu"])
def device(request):
    return request.param


class Bed:
    def __init__(self, device, h, c=None, dx=0.1, hz=256, soil=SAND):
        from hma.world.avalanche import Avalanche

        self.dx = dx
        self.density = soil.density
        self.flow = Avalanche(len(h), dx, 1 / hz, device, soil)
        self.h = wp.array(h, dtype=float, device=device)
        self.c = wp.zeros_like(self.h)
        if c is not None:
            self.c.assign(c)
        self.graph = None
        if self.flow.device.is_cuda:
            with wp.ScopedCapture(device=device) as capture:
                self.flow.apply(self.h, self.c)
            self.graph = capture.graph
        self.initial = self.mass()

    def mass(self):
        ground = 2 + self.h.numpy().astype(float) + self.c.numpy()
        return ground.sum(axis=(1, 2)) * (self.density * self.dx**2)

    def advance(self, steps):
        for _ in range(steps):
            if self.graph:
                wp.capture_launch(self.graph)
            else:
                self.flow.apply(self.h, self.c)
        np.testing.assert_allclose(self.mass(), self.initial, atol=0.001, rtol=0)
        return self.h.numpy().copy()


def test_slope_stays_behind_blade_until_withdrawal(device):
    h = np.zeros((1, 200, 200), dtype=np.float32)
    h[:, :100] = 0.2
    bed = Bed(device, h)
    pose = np.zeros((1, 2, 7), dtype=np.float32)
    pose[:, :, 6] = 1
    points = wp.zeros(1, dtype=wp.vec3, device=device)
    for z in (-1.24, 1.0):
        pose[0, 1, 2] = z
        tool = wp.array(pose, dtype=wp.transform, device=device)
        for _ in range(bed.flow.period):
            bed.flow.apply(bed.h, bed.c, tool, points)
        surface = bed.h.numpy()
        assert surface[0, 100, 110] > 0
        assert (surface[0, 100, 100] > 0) == (z > 0)
        np.testing.assert_allclose(bed.mass(), bed.initial, atol=0.001, rtol=0)


def test_cohesion_supports_a_steeper_slope(device):
    x = np.indices((8, 8))[0]
    h = np.array([0.07 * x, 0.12 * x], dtype=np.float32)
    sand = Bed(device, h).advance(64)
    clay = Bed(device, h, soil=SOILS["clay"]).advance(64)
    assert sand[0, 0, 0] > 0
    np.testing.assert_array_equal(clay[0], h[0])
    assert clay[1, 0, 0] > 0


def test_only_oversteep_diagonal_flows(device):
    x, y = np.indices((8, 8))
    h = np.array([0.05 * x, 0.04 * (x + y), 0.045 * (x + y)], dtype=np.float32)
    c = np.full_like(h, 0.1)
    bed = Bed(device, h, c)
    after = bed.advance(64)
    np.testing.assert_array_equal(after[:2], h[:2])
    np.testing.assert_array_equal(bed.c.numpy()[:2], c[:2])
    assert after[2, 0, 0] > 0
    assert after[2, -1, -1] < h[2, -1, -1]


def test_compacted_corner_sheds_loose_soil_without_wraparound(device):
    h = np.full((1, 16, 16), -2, dtype=np.float32)
    c = np.zeros_like(h)
    h[0, 0, 0] = 0
    c[0, 0, 0] = 0.15
    bed = Bed(device, h, c)
    first = bed.advance(8)
    assert -2 < first[0, 0, 0] < 0
    assert first[0, 0, 1] == first[0, 1, 0] > first[0, 1, 1] > -2
    assert np.all(first[:, 2:, :] == -2) and np.all(first[:, :, 2:] == -2)
    assert bed.c.numpy()[0, 0, 0] == pytest.approx(0.15 * (2 + first[0, 0, 0]) / 2, abs=1e-7)
    settled = bed.advance(512)
    assert settled.min() >= -2 and settled.max() < first.max()
    assert np.count_nonzero(bed.c.numpy()) == 1 and bed.c.numpy().min() >= 0


@pytest.mark.parametrize("dx", [0.1, 0.05, 0.025])
def test_relaxation_into_compacted_rut_cannot_raise_column_energy(device, dx):
    h = np.zeros((2, 10, 10), np.float32)
    h[:, :, 5:] = -0.6 * dx
    c = np.zeros_like(h)
    c[1, :, 5:] = 0.15
    bed = Bed(device, h, c, dx=dx)

    def energy():
        top = bed.h.numpy().astype(float)
        mass = (2 + top + bed.c.numpy()) * bed.density * dx**2
        return (mass * 9.81 * (top - 2) / 2).sum(axis=(1, 2))

    initial = energy()
    bed.advance(8)
    assert energy()[0] < initial[0]
    assert energy()[1] <= initial[1] + 1e-8
    np.testing.assert_allclose(bed.mass(), bed.initial, rtol=0, atol=1e-6)


def test_pit_and_heap_relax_at_consistent_rates_across_grids(device):
    slopes = []
    for dx in (0.1, 0.05):
        n = round(3 / dx)
        h = np.zeros((2, n, n), dtype=np.float32)
        centre = slice(2 * n // 5, 3 * n // 5)
        h[0, centre, centre] = 0.4
        h[1, centre, centre] = -0.4
        bed = Bed(device, h, dx=dx)
        early = bed.advance(8)
        assert early[0, centre.start - 1, n // 2] > 0 > early[1, centre.start - 1, n // 2]
        assert np.max(np.diff(early[0], axis=0)) > dx
        after = bed.advance(256 - 8)
        np.testing.assert_array_equal(after[0], -after[1])
        np.testing.assert_array_equal(Bed(device, h, dx=dx, hz=512).advance(512), after)
        slopes.append(np.max(np.diff(after, axis=1)) / dx)
        settled = bed.advance(7 * 256)
        assert 0 < settled.max() < after.max() < 0.4
        assert -0.4 < after.min() < settled.min() < 0
        for direction in (1, 2):
            assert np.max(np.abs(np.diff(settled, axis=direction))) / dx < 0.59
        diagonal = settled[:, 1:, 1:] - settled[:, :-1, :-1]
        assert np.max(np.abs(diagonal)) / (dx * np.sqrt(2)) < 0.59
    assert 0.58 < slopes[0] < 1
    assert slopes[1] == pytest.approx(slopes[0], rel=0.05)


def test_masked_reset_preserves_neighbour_phase_and_full_reset_repeats(device):
    h = np.zeros((2, 20, 20), dtype=np.float32)
    h[:, 10, 10] = 1
    bed = Bed(device, h)
    np.testing.assert_array_equal(bed.advance(7), h)
    bed.flow.reset(np.array([True, False]))
    first = bed.advance(1)
    np.testing.assert_array_equal(first[0], h[0])
    assert 0 < first[1, 10, 10] < 1
    np.testing.assert_array_equal(bed.advance(7)[0], first[1])
    bed.flow.reset()
    bed.h.assign(h)
    np.testing.assert_array_equal(bed.advance(7), h)
    np.testing.assert_array_equal(bed.advance(1)[1], first[1])


@pytest.mark.parametrize("mask", [None, [True, False]])
def test_reset_forgets_the_bucket_of_an_interrupted_pass(device, monkeypatch, mask):
    from hma.world import avalanche

    launch = wp.launch

    def interrupted(kernel, *args, **kwargs):
        if kernel in (avalanche._relax_cpu, avalanche._relax_cuda):
            raise KeyboardInterrupt
        return launch(kernel, *args, **kwargs)

    h = np.zeros((2, 200, 200), dtype=np.float32)
    h[:, :100] = 0.2
    used, fresh = Bed(device, h), Bed(device, h)
    points = wp.zeros(1, dtype=wp.vec3, device=device)

    def sweep(bed, z, steps):
        pose = np.zeros((2, 2, 7), dtype=np.float32)
        pose[:, :, 6] = 1
        pose[:, 1, 2] = z
        tool = wp.array(pose, dtype=wp.transform, device=device)
        for _ in range(steps):
            bed.flow.apply(bed.h, bed.c, tool, points)

    period = used.flow.period
    for bed in (used, fresh):
        bed.h.assign(h)
        bed.flow.reset()
    sweep(used, -1.4, period - 1)
    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(wp, "launch", interrupted)
        sweep(used, -1.4, 1)
    assert np.isfinite(used.flow.ceiling.numpy()).any(axis=(1, 2)).all()
    used.flow.reset(None if mask is None else np.array(mask))
    used.h.assign(h)
    for z in (3, -1.1):
        for bed in (used, fresh):
            sweep(bed, z, period)
    assert np.isfinite(fresh.flow.ceiling.numpy()).any(axis=(1, 2)).all()
    for a, b in ((used.flow.ceiling, fresh.flow.ceiling), (used.h, fresh.h), (used.c, fresh.c)):
        assert a.numpy()[0].tobytes() == b.numpy()[0].tobytes()


@pytest.mark.skipif(os.getenv("HMA_TEST_CUDA") != "1", reason="set HMA_TEST_CUDA=1")
def test_cuda_graph_matches_cpu_on_full_grid():
    h = np.zeros((2, 400, 400), dtype=np.float32)
    h[0, 110:121, 104:157] = -0.35
    h[1, -9:, -15:] = 0.6
    c = np.full_like(h, 0.05)
    cpu = Bed("cpu", h, c, dx=0.05, hz=512)
    gpu = Bed("cuda:0", h, c, dx=0.05, hz=512)
    np.testing.assert_allclose(gpu.advance(64), cpu.advance(64), atol=1e-6)
    np.testing.assert_allclose(gpu.c.numpy(), cpu.c.numpy(), atol=1e-6)
