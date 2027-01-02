"""Dry soil on isolated patches of the column bed."""

import numpy as np
import pytest

from hma.world.material import SAND, SOILS

wp = pytest.importorskip("warp")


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
    from hma.world.shell import _steel

    h = np.zeros((1, 200, 200), dtype=np.float32)
    h[:, :100] = 0.2
    bed = Bed(device, h)
    pose = np.zeros((1, 2, 7), dtype=np.float32)
    pose[:, :, 6] = 1
    steel = _steel(np.zeros((1, 3), dtype=np.float32), len(h), device)
    for z in (-1.24, 1.0):
        pose[0, 1, 2] = z
        tool = wp.array(pose, dtype=wp.transform, device=device)
        for _ in range(bed.flow.period):
            bed.flow.apply(bed.h, bed.c, tool, steel)
        surface = bed.h.numpy()
        assert surface[0, 100, 110] > 0
        assert (surface[0, 100, 100] > 0) == (z > 0)
        np.testing.assert_allclose(bed.mass(), bed.initial, atol=0.001, rtol=0)


def test_steel_in_soil_blocks_every_column_it_stands_in(device):
    """Blocks of steel are skipped only where they change nothing, also at a trench's edge."""
    from hma.world.articulation import articulated_model
    from hma.world.avalanche import Avalanche
    from hma.world.shell import Shell

    dx, n = 0.05, 80
    steel = Shell(articulated_model(tracks=True, soil_dx=dx), 1, dx, 1 / 256, device).steel
    points = steel.points.numpy()
    axis = (np.arange(n) - (n - 1) / 2) * dx
    ground = np.zeros((1, n, n), dtype=np.float32)
    ground[:] = -0.18 * np.clip(0.5 + (0.5 - np.abs(axis + 0.009)) / dx, 0, 1)
    s = np.sqrt(0.5)
    poses = [[0.017, 0.041, 0.75, 0, -s, 0, s], [0.3, -0.2, 0.5, 0.1, -0.7, 0.2, 0.6]]
    boxes, groups = steel.half.numpy(), steel.group_half.numpy()
    found = []
    for half, group in ((boxes, groups), (np.full_like(boxes, 9), np.full_like(groups, 9))):
        steel.half.assign(half)
        steel.group_half.assign(group)
        for pose in np.array(poses, dtype=np.float32):
            pose[3:] /= np.linalg.norm(pose[3:])
            slopes = Avalanche(
                1, dx, 1 / 256, device, bounds=(points.min(axis=0), points.max(axis=0))
            )
            slopes.clock.fill_(slopes.period - 1)
            h = wp.array(ground, dtype=float, device=device)
            tool = wp.array([[pose, pose]], dtype=wp.transform, device=device)
            slopes.apply(h, wp.zeros_like(h), tool, steel)
            found.append((slopes.ceiling.numpy(), h.numpy()))
    for few, every in zip(found[:2], found[2:], strict=True):
        assert np.isfinite(every[0]).any()
        np.testing.assert_array_equal(few[0], every[0])
        np.testing.assert_array_equal(few[1], every[1])
    assert found[0][1][0, 35, 49] <= ground[0, 35, 49]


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

    launch, launch_tiled = wp.launch, wp.launch_tiled

    def interrupted(kernel, *args, **kwargs):
        if kernel is avalanche._relax_cpu:
            raise KeyboardInterrupt
        return launch(kernel, *args, **kwargs)

    def tiled(kernel, *args, **kwargs):
        if kernel is avalanche._relax_cuda:
            raise KeyboardInterrupt
        return launch_tiled(kernel, *args, **kwargs)

    from hma.world.shell import _steel

    h = np.zeros((2, 200, 200), dtype=np.float32)
    h[:, :100] = 0.2
    used, fresh = Bed(device, h), Bed(device, h)
    steel = _steel(np.zeros((1, 3), dtype=np.float32), len(h), device)

    def sweep(bed, z, steps):
        pose = np.zeros((2, 2, 7), dtype=np.float32)
        pose[:, :, 6] = 1
        pose[:, 1, 2] = z
        tool = wp.array(pose, dtype=wp.transform, device=device)
        for _ in range(steps):
            bed.flow.apply(bed.h, bed.c, tool, steel)

    period = used.flow.period
    for bed in (used, fresh):
        bed.h.assign(h)
        bed.flow.reset()
    sweep(used, -1.4, period - 1)
    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(wp, "launch", interrupted)
        patch.setattr(wp, "launch_tiled", tiled)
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


@pytest.mark.parametrize("dx", [0.1, 0.05, 0.025])
def test_a_bucket_that_is_nowhere_leaves_the_other_sites_alone(device, dx):
    from hma.world.shell import _steel

    n = round(20 / dx)
    h = np.zeros((3, n, n), dtype=np.float32)
    h[:, : n // 2] = 0.2
    bed = Bed(device, h, dx=dx)
    pose = np.zeros((3, 2, 7), dtype=np.float32)
    pose[:, :, 6] = 1
    pose[1] = np.nan
    flow = bed.flow
    around = wp.full((9, *flow.ceiling.shape[1:]), wp.vec2(7.0), dtype=wp.vec2, device=device)
    flow._slope.levels = around[3:6]
    flow.steel(
        bed.h,
        wp.array(pose, dtype=wp.transform, device=device),
        _steel(np.zeros((1, 3), dtype=np.float32), len(h), device),
    )
    levels = around.numpy()
    assert (levels[3] != 7).any() and levels[3].tobytes() == levels[5].tobytes()
    assert (levels[[0, 1, 2, 6, 7, 8]] == 7).all()


@pytest.mark.cuda
def test_cuda_graph_matches_cpu_on_full_grid():
    h = np.zeros((2, 400, 400), dtype=np.float32)
    h[0, 110:121, 104:157] = -0.35
    h[1, -9:, -15:] = 0.6
    c = np.full_like(h, 0.05)
    cpu = Bed("cpu", h, c, dx=0.05, hz=512)
    gpu = Bed("cuda:0", h, c, dx=0.05, hz=512)
    np.testing.assert_allclose(gpu.advance(64), cpu.advance(64), atol=1e-6)
    np.testing.assert_allclose(gpu.c.numpy(), cpu.c.numpy(), atol=1e-6)


class Divided:
    """A bed whose wide columns keep contact cells, or the same ground on a 25 mm grid."""

    def __init__(self, device, dx, ground, compaction=0.0, soil=SAND):
        from types import SimpleNamespace

        from hma.world.avalanche import Avalanche

        self.k = k = 4 if dx > 0.03 else 1
        self.n = n = len(ground) // k
        self.cell, self.density = dx / k, soil.density
        parts = ground.reshape(n, k, n, k).transpose(0, 2, 1, 3).reshape(1, n, n, k * k)
        self.h = wp.array(parts.mean(-1), dtype=float, device=device)
        self.c = wp.full_like(self.h, compaction)
        tool = None
        if k > 1:
            kept = np.concatenate((parts, parts.mean(-1, keepdims=True)), axis=-1)
            kept = wp.array(kept, dtype=float, device=device)
            tool = SimpleNamespace(_subcells=kept, uneven=wp.zeros(1, dtype=float, device=device))
        self.tool, self.zone = tool, wp.zeros(1, dtype=wp.vec4i, device=device)
        self.flow = Avalanche(1, dx, 1 / 256, device, soil, zone=self.zone, tool=tool)
        self.flow.change = wp.zeros(1, dtype=wp.float64, device=device)

    def ground(self):
        from hma.world.column import spread

        if self.k == 1:
            return self.h.numpy()[0].astype(float)
        parts = spread(self.h, self.tool._subcells)[0].astype(float)
        np.testing.assert_allclose(parts.mean(-1), self.h.numpy()[0], atol=1e-6, rtol=0)
        n, k = self.n, self.k
        return parts.reshape(n, n, k, k).transpose(0, 2, 1, 3).reshape(n * k, n * k)

    def mass(self):
        return (self.h.numpy().astype(float) + self.c.numpy()).sum()

    def energy(self):
        """Columns share one compaction, so it weighs on the mean height."""
        kept = (self.h.numpy().astype(float) * self.c.numpy()).sum() * (self.k * self.cell) ** 2
        potential = (self.ground() ** 2).sum() * self.cell**2
        return 0.5 * 9.81 * self.density * (potential + kept)

    def advance(self, passes):
        for _ in range(passes * self.flow.period):
            self.flow.apply(self.h, self.c)
        return self.ground()


def _steepest(ground, cell):
    diagonal = ground[1:, 1:] - ground[:-1, :-1], ground[1:, :-1] - ground[:-1, 1:]
    steps = [np.diff(ground, axis=0), np.diff(ground, axis=1)]
    steps += [step / np.sqrt(2) for step in diagonal]
    return max(np.abs(step).max() for step in steps) / cell


def _spikes(cell):
    """A heap and a slot, both narrower than a 100 mm column and out of line with it."""
    x = (np.arange(round(2.4 / cell)) + 0.5) * cell - 1.2
    x, y = np.meshgrid(x, x, indexing="ij")
    heap = (np.abs(x + 0.525) < 0.1) & (np.abs(y + 0.025) < 0.05)
    slot = (np.abs(x - 0.55) < 0.05) & (np.abs(y - 0.0125) < 0.3)
    return np.where(heap, 0.6, 0) - np.where(slot, 0.4, 0)


@pytest.mark.parametrize("dx", [0.1, 0.05])
def test_heap_within_a_column_settles_as_on_a_fine_grid(device, dx):
    bed = Divided(device, dx, _spikes(dx / 4))
    fine = Divided(device, 0.025, _spikes(0.025))
    mass, energy, early = bed.mass(), bed.energy(), []
    for _ in range(24):
        bed.advance(1)
        assert bed.energy() < energy
        energy = bed.energy()
        early.append(_steepest(bed.ground(), bed.cell))
    settled = bed.advance(5 * 256 // bed.flow.period)
    reference = fine.advance(5 * 256 + 24 * bed.flow.period)
    assert early[3] > 1 > 0.5774 * 1.005 > _steepest(settled, bed.cell)
    assert settled.max() == pytest.approx(reference.max(), abs=0.01)
    assert settled.min() == pytest.approx(reference.min(), abs=0.01)
    assert bed.mass() == pytest.approx(mass, abs=1e-6)
    assert bed.flow.change.numpy()[0] == pytest.approx(0, abs=1e-6)


def test_loosened_cells_keep_mass_and_never_gain_energy(device):
    bed = Divided(device, 0.1, _spikes(0.025), compaction=0.1)
    mass, energy, height = bed.mass(), bed.energy(), bed.h.numpy().sum(dtype=float)
    for _ in range(64):
        bed.advance(1)
        assert bed.energy() <= energy + 1e-6
        energy = bed.energy()
    assert bed.h.numpy().sum(dtype=float) > height + 0.01
    assert bed.c.numpy().min() >= 0
    assert bed.mass() == pytest.approx(mass, abs=1e-5)
    assert bed.flow.change.numpy()[0] == pytest.approx(0, abs=1e-5)


def test_cells_around_the_bucket_wait_until_it_leaves(device):
    start = _spikes(0.025)
    bed = Divided(device, 0.1, start)
    bed.zone.assign([[2, 6, 12, 18]])
    held = bed.advance(32)
    np.testing.assert_allclose(held[12:44, 28:68], start[12:44, 28:68], atol=1e-6)
    assert _steepest(held[48:], 0.025) < _steepest(start[48:], 0.025)
    bed.zone.zero_()
    assert _steepest(bed.advance(160), 0.025) < 0.5774 * 1.005


@pytest.mark.parametrize("dx", [0.1, 0.05])
def test_isolated_step_settles_with_or_without_tiny_roughness(device, dx):
    step = np.zeros((48, 48))
    step[24:28, 24:28] = 0.55 * dx
    results = []
    for jitter in (0, 0.0001):
        ground = step.copy()
        ground[24, 24:26] += [jitter, -jitter]
        bed = Divided(device, dx, ground)
        mass, energy = bed.mass(), bed.energy()
        results.append(bed.advance(8))
        assert bed.mass() == pytest.approx(mass, abs=1e-6)
        assert bed.energy() <= energy
    np.testing.assert_allclose(*results, atol=0.0001)
    assert _steepest(results[0], dx / 4) < _steepest(step, dx / 4) / 2


def test_a_wide_field_of_steps_settles_everywhere_on_the_first_pass(device):
    x, y = np.indices((80, 80))
    high = (x + y) % 2 == 1
    level = np.where(high, 0.055, 0.0)
    bed = Divided(device, 0.1, np.kron(level, np.ones((4, 4))))
    before = bed.mass()
    bed.advance(1)
    after = bed.h.numpy()[0]
    assert np.all(after[high] < 0.054)
    assert np.all(after[~high] > 0.001)
    assert bed.mass() == pytest.approx(before, abs=1e-5)


@pytest.mark.parametrize("jitter", [0, 0.0001])
def test_ground_no_one_has_disturbed_keeps_the_slope_of_its_columns(device, jitter):
    x = np.indices((24, 24))[0]
    level = np.kron(0.05 * x, np.ones((4, 4)))
    level[48, 48:50] += [jitter, -jitter]
    bed = Divided(device, 0.1, level)
    before = bed.h.numpy().copy()
    bed.advance(8)
    np.testing.assert_array_equal(bed.h.numpy(), before)
