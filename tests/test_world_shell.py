"""Bucket steel on a dry bed, independent of lip removal and payload forces."""

from dataclasses import replace

import mujoco as mj
import numpy as np
import pytest

from hma.machine.kinematics import BOOM_PIVOT, inverse_kinematics
from hma.machine.mass import TUMBLER
from hma.world.articulation import articulated_model
from hma.world.balance import _triangles
from hma.world.drive import RADIUS
from hma.world.material import SAND, SOILS

wp = pytest.importorskip("warp")


@pytest.fixture(scope="module", params=[0.1, 0.05])
def grid(request):
    return articulated_model(tracks=True, soil_dx=request.param), request.param


class Bed:
    def __init__(self, grid, count=1, device="cpu", soil=SAND, workers=None):
        from hma.world.shell import Shell

        model, dx = grid
        self.shell = Shell(model, count, dx, model.opt.timestep, device, soil)
        if workers is not None:
            self.shell._finders = self.shell._warps = workers
        n = round(20 / dx)
        self.h = wp.zeros((count, n, n), dtype=float, device=device)
        self.c = wp.zeros_like(self.h)
        self.pose = wp.zeros((count, 2), dtype=wp.transform, device=device)
        self.v = wp.zeros((count, 2), dtype=wp.spatial_vector, device=device)
        self.f = wp.zeros_like(self.v)
        if self.h.device.is_cpu:
            self.pose.numpy()[:, 1, [2, 4, 6]] = [0.75, -np.sqrt(0.5), np.sqrt(0.5)]

    def apply(self):
        self.f.zero_()
        self.shell.apply(self.h, self.c, self.pose, self.v, self.f)

    def copy_soil(self, other):
        """Give this bed the soil of another, with the shape it has within a column."""
        mine, theirs = self.shell.bed, other.shell.bed
        for a, b in ((self.h, other.h), (self.c, other.c)):
            a.assign(b)
        mine.subcells.assign(theirs.subcells)
        mine.uneven.assign(theirs.uneven)

    def contact_cells(self):
        """The soil on the grid the steel meets it on."""
        bed, n = self.shell.bed, self.h.shape[1]
        local, top = bed.subcells.numpy().astype(float), self.h.numpy()[..., None].astype(float)
        mean, local = local[..., 16:], local[..., :16]
        below = top + (local - mean) * (top + 2) / (mean + 2)
        cells = np.where(top < mean, below, local + top - mean)
        return cells.reshape(-1, n, n, 4, 4).swapaxes(2, 3).reshape(-1, 4 * n, 4 * n)

    def state(self):
        return [a.numpy().tobytes() for a in (self.h, self.c, self.f, self.shell.stored)]


def test_resting_runner_props_machine_with_lip_clear(grid):
    model, _ = grid
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, 0)
    data.qpos[7:11] = inverse_kinematics([4.3, BOOM_PIVOT[1], 0.6], np.pi)
    weight = -model.body_mass.sum() * model.opt.gravity[2]
    bed = Bed(grid)
    wrist = data.body("bucket")
    low, high = 0.0, 0.05
    for _ in range(16):
        tilt = (low + high) / 2
        s, c = np.sin(tilt), np.cos(tilt)
        data.qpos[2] = TUMBLER * s + RADIUS * (1 - c)
        data.qpos[3:7] = [np.cos(tilt / 2), 0, -np.sin(tilt / 2), 0]
        mj.mj_forward(model, data)
        bed.pose.numpy()[0, 1] = np.r_[wrist.xpos, wrist.xquat[[1, 2, 3, 0]]]
        bed.apply()
        _, torque, _, _, _, load = bed.f.numpy()[0, 1]
        pivot = -TUMBLER * c - RADIUS * s
        support = (wrist.xpos[0] - pivot) * load - torque
        demand = (data.subtree_com[0, 0] - pivot) * weight
        if support > demand:
            low = tilt
        else:
            high = tilt
    assert support == pytest.approx(demand, rel=0.001)
    assert 0.2 * weight < load < 0.3 * weight
    assert 2 * TUMBLER * s > 0.05
    assert data.site("bucket_tip").xpos[2] > 0.5
    assert not bed.shell.stored.numpy().any()
    for speed in (-0.05, 0.05):
        bed.v.numpy()[0, 1, 4] = speed
        bed.apply()
        lateral = bed.f.numpy()[0, 1, 4]
        assert 0.28 < -np.sign(speed) * lateral / load < 0.4


def test_leading_steel_resists_sideways_backwards_down_and_rotation(grid):
    bed = Bed(grid, 5)
    bed.pose.numpy()[:, 1] = [0, 0, 0.91, 0, 1, 0, 0]
    twist = bed.v.numpy()[:, 1]
    twist[:, 3:] = [[0, 1, 0], [0, -1, 0], [1, 0, 0], [0, 0, -1], [0, 0, 0]]
    twist[4, 1] = 1
    bed.apply()
    wrench = bed.f.numpy()
    assert np.all((wrench[:, 1] * twist).sum(axis=1) < -100)
    np.testing.assert_array_equal(wrench[:, 0], 0)
    h = bed.h.numpy()
    np.testing.assert_array_equal(h[3:], 0)
    assert np.all(h[:3].min(axis=(1, 2)) < 0)
    np.testing.assert_allclose(h.sum(axis=(1, 2), dtype=float), 0, atol=1e-6)
    np.testing.assert_array_equal(bed.c.numpy(), 0)


def test_heel_and_cheeks_grade_ahead_and_leave_less_for_a_second_pass(grid):
    _, dx = grid
    bed = Bed(grid, 5)
    h = bed.h.numpy()
    velocity = np.array([[1, 0], [-1, 0], [0, 1], [0, -1], [0.6, 0.8]])
    bed.v.numpy()[:, 1, 3:5] = velocity
    x = dx * (np.arange(h.shape[1]) - (h.shape[1] - 1) / 2)
    dt = bed.shell.dt
    moved = []
    for _ in range(2):
        before = h.copy()
        work = np.zeros(len(h))
        for step in range(round(0.125 / dt)):
            bed.pose.numpy()[:, 1, :2] = step * dt * velocity
            bed.apply()
            work -= dt * (bed.f.numpy()[:, 1, 3:5] * velocity).sum(axis=1)
        delta = (h.astype(float) - before) * SAND.density * dx**2
        moment = np.column_stack((delta.sum(axis=2) @ x, delta.sum(axis=1) @ x))
        assert np.all((moment * velocity).sum(axis=1) > 0.1)
        np.testing.assert_allclose(delta.sum(axis=(1, 2)), 0, atol=1e-4)
        assert np.all(work > (delta * (h + before) * 4.905).sum(axis=(1, 2)))
        moved.append(delta.clip(min=0).sum(axis=(1, 2)))
    assert np.all(moved[1] < moved[0])


def test_draw_leaves_forward_sweep_to_lip_but_back_pushes_soil(grid):
    bed = Bed(grid, 3)
    bed.pose.numpy()[:, 1] = [0, 0, 0.96, 0, 1, 0, 0]
    bed.pose.numpy()[2, 1, 2] = 1.15
    bed.v.numpy()[:, 1, 3] = [-1, 1, 1]
    bed.apply()
    np.testing.assert_array_equal(bed.h.numpy()[[0, 2]], 0)
    assert bed.h.numpy()[1].min() < 0 < bed.h.numpy()[1].max()


def test_back_and_cheeks_clear_intact_wall_during_sweep(grid):
    """Without slides, which would bring more soil against the steel."""
    model, dx = grid
    bed = Bed(grid, 3)
    bed.shell.bed.slides = 0
    h = bed.h.numpy()
    x = dx * (np.arange(h.shape[1]) - (h.shape[1] - 1) / 2)
    h[0, x < 0, :] = h[1, :, x < 0.5] = h[2, :, x > -0.5] = -0.18
    initial = h.astype(float)
    pose = bed.pose.numpy()[:, 1]
    pose[:, 2] = 0.65
    velocity = bed.v.numpy()[:, 1, 3:5]
    velocity[:] = [[1, 0], [0, 1], [0, -1]]
    names = ("bucket_shell", "bucket_cheek_1", "bucket_cheek_2")
    vertices = np.vstack([_triangles(model, model.geom(name)) for name in names])
    steel = np.unique(vertices.reshape(-1, 3), axis=0)[:, [2, 1, 0]] * [-1, 1, 1]
    work = np.zeros(len(h))
    for _ in range(round(0.5 / bed.shell.dt)):
        bed.apply()
        work -= bed.shell.dt * (bed.f.numpy()[:, 1, 3:5] * velocity).sum(axis=1)
        p = pose[:, None, :3] + steel
        cells = bed.contact_cells()
        index = p[:, :, :2] / bed.shell.bed.cell + 0.5 * (cells.shape[1] - 1)
        i, j = index.astype(int).transpose(2, 0, 1)
        a, b = (index % 1).transpose(2, 0, 1)
        w = np.arange(len(h))[:, None]
        left = (1 - b) * cells[w, i, j] + b * cells[w, i, j + 1]
        right = (1 - b) * cells[w, i + 1, j] + b * cells[w, i + 1, j + 1]
        assert np.max((1 - a) * left + a * right - p[:, :, 2]) < 0.05
        pose[:, :2] += velocity * bed.shell.dt
    delta = (h - initial) * SAND.density * dx**2
    np.testing.assert_allclose(delta.sum(axis=(1, 2)), 0, atol=1e-4)
    assert np.all(work > (delta * (h + initial) * 4.905).sum(axis=(1, 2)))


def test_bank_slides_past_the_bucket_but_not_through_it(grid):
    """The bucket stands in the edge of a bank with its mouth to the low side."""
    bed = Bed(grid)
    h = bed.h.numpy()
    h[0, h.shape[1] // 2 :] = 0.2
    h[0, : h.shape[1] // 2] = -0.2
    total = h.sum(dtype=float)
    bed.pose.numpy()[0, 1] = [0, 0, 0.6, 0, 1, 0, 0]
    before = bed.contact_cells()[0]
    for _ in range(64):
        bed.apply()
    after = bed.contact_cells()[0]
    cell = bed.shell.bed.cell
    x = cell * (np.arange(len(after)) - (len(after) - 1) / 2)
    behind, beside = abs(x) < 0.35, (abs(x) > 0.5) & (abs(x) < 0.55)
    edge = slice(len(x) // 2, len(x) // 2 + round(0.05 / cell))
    np.testing.assert_array_equal(after[edge][:, behind], before[edge][:, behind])
    assert (after[edge][:, beside] < 0.1).all()
    assert h.sum(dtype=float) == pytest.approx(total, abs=1e-5)
    means = after.reshape(h.shape[1], 4, h.shape[1], 4).mean(axis=(1, 3))
    np.testing.assert_allclose(means, h[0], atol=1e-6)


def _lifted(bed, cells, packed):
    """Energy the soil gained since it had these contact cells and this compaction."""
    change = 0.0
    for sign, h, c in ((1, bed.contact_cells(), bed.c.numpy().astype(float)), (-1, cells, packed)):
        c = np.broadcast_to(c[:, :, None, :, None], (*c.shape[:2], 4, c.shape[2], 4))
        change += sign * (h + 2 + c.reshape(h.shape)) * (h - 2)
    return change.sum(axis=(1, 2)) * SAND.density * (bed.shell.bed.dx / 4) ** 2 * 9.81 / 2


def test_lifting_compacted_soil_costs_work_and_downhill_flow_cannot_drive_tool(grid):
    _, dx = grid
    costs = []
    for soil in (SAND, replace(SAND, density=2 * SAND.density)):
        bed = Bed(grid, 2, soil=soil)
        bed.shell.bed.slides = 0
        h, c = bed.h.numpy(), bed.c.numpy()
        edge = h.shape[2] // 2 + round(0.6 / dx)
        h[0, :, edge:] = 0.5
        h[1, :, edge:] = -0.5
        c.fill(0.125)
        before, packed = bed.contact_cells(), c.astype(float)
        mass = h.astype(float) + 2 + c
        bed.v.numpy()[:, 1, 4] = 0.5
        bed.apply()
        after = h.astype(float) + 2 + c
        kg = SAND.density * dx**2
        np.testing.assert_allclose((after - mass).sum(axis=(1, 2)) * kg, 0, atol=1e-4)
        assert 0 < c.min() < 0.125
        rise = _lifted(bed, before, packed)
        assert rise[0] > 0 > rise[1]
        costs.append(-bed.f.numpy()[:, 1, 4] * bed.shell.dt * 0.5)
        assert (costs[-1] > 0).all()
    np.testing.assert_allclose(costs[1] - costs[0], rise.clip(min=0), atol=1e-4)


def test_slow_push_pays_to_raise_soil_onto_a_tall_contact_cell(grid):
    bed, dx = Bed(grid), grid[1]
    bed.shell.bed.slides = 0
    for panels in (bed.shell.points, bed.shell.areas, bed.shell.spans, bed.shell.probes):
        panels.zero_()
    bed.shell.points.numpy()[0] = [0.1, 0, 0.68]
    bed.shell.enclose()
    bed.shell.areas.numpy()[0] = [0.05, 0, 0]
    bed.pose.numpy()[0, 1] = [-0.1, 0, -0.685, 0, 0, 0, 1]
    bed.v.numpy()[0, 1, 3] = 0.005
    cells = bed.shell.bed.subcells.numpy().reshape(1, *bed.h.shape[1:], 17)
    row, part = divmod(round(0.3 / (dx / 4) + 2 * bed.h.shape[1] - 0.5), 4)
    middle = bed.h.shape[1] // 2
    cells[0, row, middle - 2 : middle + 2, :16] = -0.2
    cells[0, row, middle - 2 : middle + 2, 4 * part : 4 * part + 4] = 0.6
    bed.shell.bed.uneven.fill_(0.6)
    before = bed.contact_cells()
    bed.apply()
    paid = -bed.f.numpy()[0, 1, 3] * 0.005 * bed.shell.dt
    assert abs(bed.h.numpy()).sum() > 0
    assert paid >= _lifted(bed, before, np.zeros(bed.h.shape))[0] - 1e-6


def test_steel_pays_for_the_lift_of_every_contact_cell(grid):
    """Level pushes up a bank, inside and across the edge of the bed, then one that presses down."""
    _, dx = grid
    costs = []
    for soil in (SAND, replace(SAND, density=2 * SAND.density)):
        rng = np.random.default_rng(3)
        bed = Bed(grid, 3, soil=soil)
        bed.shell.bed.slides = 0
        within = rng.uniform(-0.15, 0.15, (*bed.h.shape, 16))
        within -= within.mean(axis=3, keepdims=True)
        bed.h.numpy()[:] = rng.uniform(-0.1, 0.1, bed.h.shape)
        bed.h.numpy()[:, :, bed.h.shape[2] // 2 + round(0.6 / dx) :] += 0.5
        bed.c.numpy()[:] = rng.uniform(0, 0.1, bed.h.shape)
        cells = bed.shell.bed.subcells.numpy()
        cells[..., :16] = bed.h.numpy()[..., None] + within
        cells[..., 16] = bed.h.numpy()
        bed.shell.bed.uneven.fill_(0.3)
        bed.pose.numpy()[:, 1, 2] = 0.7
        bed.pose.numpy()[1, 1, 0] = 0.6 - 10
        bed.v.numpy()[:, 1, 4] = 0.5
        bed.v.numpy()[2, 1, 5] = -0.2
        before, packed = bed.contact_cells(), bed.c.numpy().astype(float)
        bed.apply()
        lifted = _lifted(bed, before, packed)
        costs.append(-(bed.f.numpy()[:, 1] * bed.v.numpy()[:, 1]).sum(axis=1) * bed.shell.dt)
        assert (lifted > 0.01).all()
        assert (costs[-1] >= lifted + bed.shell.stored.numpy().sum(axis=1)).all()
    np.testing.assert_allclose((costs[1] - costs[0])[:2], lifted[:2], rtol=1e-3)


def test_breakout_increases_with_burial_and_adhesion_and_ceases_in_air(grid):
    pull = []
    for soil in (SAND, SOILS["clay"]):
        bed = Bed(grid, 3, soil=soil)
        bed.pose.numpy()[:, 1, 2] = [0.9, 0.75, 0.7]
        bed.v.numpy()[:, 1, 5] = 0.2
        bed.apply()
        force = bed.f.numpy()[:, 1, 5]
        assert force[2] < force[1] < force[0] == 0
        pull.append(-force[1])
        np.testing.assert_array_equal(bed.h.numpy(), 0)
    assert pull[1] > pull[0]


def test_static_cover_weighs_on_buried_steel_and_resists_slow_lift(grid):
    loads = []
    for density in (SAND.density, 2 * SAND.density):
        bed = Bed(grid, 2, soil=replace(SAND, density=density))
        bed.pose.numpy()[:, 1, 2] = [0.75, 0.7]
        bed.apply()
        loads.append(bed.f.numpy()[:, 1, 5].copy())
        bed.v.numpy()[:, 1, 5] = 0.001
        bed.apply()
        assert np.all(bed.f.numpy()[:, 1, 5] < 0)
    cover = loads[0] - loads[1]
    assert 0 < cover[0] < cover[1]
    np.testing.assert_allclose(cover, -bed.f.numpy()[:, 1, 5] / 2, atol=0.1)


def test_rebound_gives_way_to_sustained_withdrawal_resistance(grid):
    bed = Bed(grid)
    z = bed.pose.numpy()[0, 1]
    vz = bed.v.numpy()[0, 1]
    z[2] = 0.8
    vz[5] = -0.2
    for _ in range(64):
        bed.apply()
        z[2] += vz[5] * bed.shell.dt
    vz[5] = 0.2
    for step in range(40):
        bed.apply()
        if step >= 8:
            assert bed.f.numpy()[0, 1, 5] < 0
        z[2] += vz[5] * bed.shell.dt


def test_partial_support_weights_pressure_and_damping_before_averaging(grid):
    bed = Bed(grid, 3)
    bed.shell.points.zero_()
    bed.shell.areas.zero_()
    bed.shell.spans.zero_()
    bed.shell.enclose()
    bed.shell.probes.zero_()
    bed.shell.areas.numpy()[0] = [0, 0, -1]
    bed.pose.numpy()[:, 1] = [0, 0, -0.02, 0, 0, 0, 1]
    h = bed.h.numpy()
    for speed in (0, -0.1):
        bed.shell.reset()
        h[:] = 0
        h[1, :, : h.shape[2] // 2] = -0.1
        h[2, :, : h.shape[2] // 2] = -0.5
        bed.v.numpy()[:, 1, 5] = speed
        bed.apply()
        load = bed.f.numpy()[:, 1, 5]
        assert load[0] >= SAND.stiffness * 0.02
        np.testing.assert_allclose(load[1:], load[0] / 2, rtol=1e-6)


def test_drag_caps_each_column_before_averaging(grid):
    bed = Bed(grid, 4)
    bed.shell.points.zero_()
    bed.shell.areas.zero_()
    bed.shell.spans.zero_()
    bed.shell.enclose()
    bed.shell.probes.zero_()
    bed.shell.areas.numpy()[0] = [0, 1, 0]
    bed.pose.numpy()[:, 1] = [0, 0, 0, 0, 0, 0, 1]
    bed.v.numpy()[:, 1, 4] = 1
    h = bed.h.numpy()
    h[0] = 0.01
    h[1:] = 0.07
    h[2, : h.shape[1] // 2] = 0.01
    h[3, : h.shape[1] // 2] = -0.01
    bed.apply()
    shallow, deep, mixed, partial = -bed.f.numpy()[:, 1, 4]
    assert shallow == pytest.approx(SAND.stiffness * 0.01)
    assert shallow < deep < SAND.stiffness * 0.07
    assert mixed == pytest.approx((shallow + deep) / 2)
    assert partial == pytest.approx(deep / 2)


@pytest.mark.parametrize("edge", [False, True])
def test_cheek_moves_a_single_high_contact_cell_without_flattening_its_neighbours(grid, edge):
    _, dx = grid
    bed = Bed(grid)
    shell = bed.shell
    shell.points.zero_()
    shell.areas.zero_()
    shell.spans.zero_()
    shell.probes.zero_()
    shell.bed.slides = 0
    shell.probes.numpy()[0, 0] = [0, 0, 0, 1]
    shell.areas.numpy()[0] = [0, 0, -1]
    bed.pose.numpy()[0, 1] = [dx / 8, dx / 4 if edge else dx / 8, 0, 0, 0, 0, 1]
    bed.v.numpy()[0, 1, 4] = 0.3
    mid = bed.h.shape[1] // 2
    cell = shell.bed.subcells.numpy()[0, mid, mid]
    cell[0] = 0.065
    if edge:
        cell[1] = -0.18
    neighbours = cell[1:16].copy()
    total = cell[:16].mean()
    cell[16] = bed.h.numpy()[0, mid, mid] = cell[:16].mean()
    shell.bed.uneven.numpy()[0] = cell[0] - cell[16]
    bed.apply()
    assert 0.025 <= cell[0] < 0.065 - 1e-4
    np.testing.assert_allclose(cell[1:16], neighbours, atol=1e-7)
    assert bed.h.numpy().sum() == pytest.approx(total, abs=1e-7)
    assert cell[16] == pytest.approx(cell[:16].mean(), abs=1e-7)


def test_relief_stops_at_yield_on_a_half_buried_patch(grid):
    _, dx = grid
    bed = Bed(grid)
    bed.shell.points.zero_()
    bed.shell.areas.zero_()
    bed.shell.spans.zero_()
    bed.shell.enclose()
    bed.shell.probes.zero_()
    bed.shell.probes.numpy()[0, 0] = [0, 0, 0, 1]
    bed.shell.areas.numpy()[0] = [0, 0, -1]
    bed.shell.bed.slides = 0
    bed.pose.numpy()[0, 1] = [0, dx / 2, 0, 0, 0, 0, 1]
    bed.v.numpy()[0, 1, 4] = 1
    h = bed.h.numpy()[0]
    mid = len(h) // 2
    h[mid:] = 0.051
    bed.apply()
    under = bed.shell.bed.subcells.numpy()[0, mid, mid, [1, 2]]
    np.testing.assert_allclose(under / 2, 0.025, atol=1e-7)


def test_empty_columns_free_tool_and_isolated_support(grid):
    bed = Bed(grid, 4)
    bed.pose.numpy()[:, 1, 2] = [1.5, 0.75, -1.3, 0.75]
    bed.pose.numpy()[1, 1, 0] = 12
    bed.h.numpy()[2:] = -2
    mid = bed.h.shape[1] // 2
    bed.h.numpy()[3, mid - round(0.425 / grid[1]), mid] = 0
    bed.v.numpy()[:, 1, 3:] = [0, 1, -0.5]
    bed.apply()
    np.testing.assert_array_equal(bed.f.numpy()[:3], 0)
    assert bed.f.numpy()[3, 1, 5] > 0
    np.testing.assert_array_equal(bed.shell.stored.numpy()[:3], 0)
    bed.h.fill_(-2)
    bed.apply()
    np.testing.assert_array_equal(bed.f.numpy(), 0)
    np.testing.assert_array_equal(bed.shell.stored.numpy(), 0)


def test_runner_contacts_outer_half_cell_but_not_beyond_bed(grid):
    bed = Bed(grid, 2)
    bed.pose.numpy()[:, 1, 2] = 0.798
    bed.pose.numpy()[:, 1, 1] = 10 + 0.354 + grid[1] * np.array([-0.25, 0.25])
    bed.apply()
    assert bed.f.numpy()[0, 1, 5] > 0
    np.testing.assert_array_equal(bed.f.numpy()[1], 0)


def test_withdrawal_spends_only_compression_work_and_reset_is_local(grid):
    bed = Bed(grid, 2)
    vz = bed.v.numpy()[:, 1, 5]
    vz[:] = -0.5
    bed.apply()
    paid = -bed.f.numpy()[:, 1, 5] * vz * bed.shell.dt
    bed.pose.numpy()[:, 1, 2] += vz * bed.shell.dt
    energy = bed.shell.stored.numpy().copy()
    assert np.all((0 < energy.sum(axis=1)) & (energy.sum(axis=1) <= paid))
    bed.shell.reset(np.array([True, False]))
    np.testing.assert_array_equal(bed.shell.stored.numpy()[0], 0)
    np.testing.assert_array_equal(bed.shell.stored.numpy()[1], energy[1])
    vz[:] = 0.1
    recovered = 0.0
    for _ in range(8):
        bed.apply()
        load = bed.f.numpy()[:, 1, 5]
        assert load[0] < 0
        recovered += (load[1] - load[0]) * vz[1] * bed.shell.dt
        bed.pose.numpy()[:, 1, 2] += vz * bed.shell.dt
    assert 0 < recovered <= energy[1].sum() + 1e-4
    bed.shell.reset()
    np.testing.assert_array_equal(bed.shell.stored.numpy(), 0)
    with pytest.raises(ValueError):
        bed.shell.reset(np.array([True, False, False]))
    with pytest.raises(ValueError):
        bed.shell.reset(np.array([1, 0]))


def test_lifting_clear_or_resetting_leaves_nothing_for_the_next_step(grid):
    used, fresh = Bed(grid, 2), Bed(grid, 2)
    used.v.numpy()[:, 1, 3:] = [0, 1, -0.5]
    used.apply()
    assert used.h.numpy().any(axis=(1, 2)).all()
    assert used.shell.stored.numpy().any(axis=1).all()
    used.h.zero_()
    used.c.zero_()
    used.shell.reset(np.array([False, True]))
    fresh.copy_soil(used)
    for z in (3, 0.75):
        for bed in (used, fresh):
            bed.pose.numpy()[0, 1, 2] = z
            bed.v.numpy()[:, 1, 3:] = [1, 0, -0.5]
            bed.apply()
        assert used.state() == fresh.state()


@pytest.mark.parametrize("mask", [None, [True, False]])
def test_reset_worlds_go_on_like_fresh_ones(grid, mask):
    used, fresh = Bed(grid, 2), Bed(grid, 2)
    used.v.numpy()[:, 1, 3:] = [0, 1, -0.5]
    used.apply()
    energy = used.shell.stored.numpy().copy()
    assert energy.any(axis=1).all()
    chosen = np.array([True, True] if mask is None else mask)
    energy[chosen] = 0
    used.shell.reset(None if mask is None else chosen)
    np.testing.assert_array_equal(used.shell.stored.numpy(), energy)
    fresh.copy_soil(used)
    for z, velocity in ((3, [1, 0, -0.5]), (0.75, [0, 0, 0.1]), (0.75, [1, 0, -0.5])):
        for bed in (used, fresh):
            bed.pose.numpy()[~chosen, 1, 2] = z
            bed.v.numpy()[:, 1, 3:] = velocity
            bed.apply()
        assert used.state() == fresh.state()


def _turned(rng, count):
    turn = rng.normal(size=(count, 4))
    return turn / np.linalg.norm(turn, axis=1, keepdims=True)


def _matrix(turn):
    rows = np.empty((3, 3))
    mj.mju_quat2Mat(rows.ravel(), turn[[3, 0, 1, 2]])
    return rows


def test_panels_feel_what_the_steel_they_stand_for_would(grid):
    from hma.world.shell import _samples

    model, _ = grid
    rng = np.random.default_rng(3)
    bed = Bed(grid, 12)
    pose = bed.pose.numpy()[:, 1]
    pose[:, 2], pose[:, 3:] = rng.uniform(-0.2, 0.7, 12), _turned(rng, 12)
    bed.apply()
    points, areas = _samples(model, 0.025 / 3)
    for felt, at in zip(bed.f.numpy()[:, 1], pose, strict=True):
        turn = _matrix(at[3:])
        r, area = points @ turn.T, (areas @ turn.T)[:, 2]
        depth = np.maximum(0, -(at[2] + r[:, 2]))
        push = depth * (SAND.stiffness * np.maximum(0, -area))
        push -= depth * SAND.density * 9.81 * np.maximum(0, area)
        size = np.abs(push).sum()
        assert felt[5] == pytest.approx(push.sum(), abs=0.01 * size)
        assert felt[0] == pytest.approx(push @ r[:, 1], abs=0.01 * size)
        assert felt[1] == pytest.approx(-push @ r[:, 0], abs=0.01 * size)


def test_every_panel_under_the_surface_is_worked_out(grid):
    rng = np.random.default_rng(5)
    bed = Bed(grid, 8)
    ground = rng.uniform(-0.1, 0.1, bed.h.shape)
    bed.h.assign(ground)
    pose, twist = bed.pose.numpy()[:, 1], bed.v.numpy()[:, 1]
    points, spans = bed.shell.points.numpy(), bed.shell.spans.numpy()
    parts, cell = bed.shell.bed.parts, bed.shell.bed.cell
    reach = 0.5 * (1 + max(1, 0.05 / cell)) - 1e-3
    seen = left_out = 0
    for speed in (0.0, 3.0):
        bed.h.assign(ground)
        bed.shell.reset()
        pose[:, :2], pose[:, 2] = rng.uniform(-1, 1, (8, 2)), np.linspace(-0.2, 1.4, 8)
        pose[:, 3:] = _turned(rng, 8)
        twist[:] = rng.uniform(-speed, speed, (8, 6))
        bed.apply()
        count, listed = bed.shell.bed.count.numpy(), bed.shell.bed.listed.numpy()
        for w in range(8):
            turn = _matrix(pose[w, 3:])
            r = points @ turn.T
            at = (pose[w, :2] + r[:, :2]) / cell + (parts * ground.shape[1] - 1) / 2
            low = pose[w, 2] + r[:, 2] - np.linalg.norm(spans @ turn[2], axis=1)
            row, col = np.rint(at[..., None] + np.arange(-3, 4)).astype(int).transpose(1, 0, 2)
            near = [np.abs(c - at[:, i, None]) < reach for i, c in enumerate((row, col))]
            patch = np.where(
                near[0][:, :, None] & near[1][:, None, :],
                ground[w][row[:, :, None] // parts, col[:, None, :] // parts],
                -2,
            )
            top = patch.max(axis=(1, 2))
            under = np.flatnonzero(low < top - 1e-5)
            worked = listed[w, : count[w]]
            assert len(np.unique(worked)) == len(worked)
            assert np.isin(under, worked).all()
            seen += len(under)
            left_out += len(points) - len(worked)
    assert seen > 0 and left_out > 0


@pytest.mark.cuda
def test_cuda_graph_matches_cpu(grid):
    cpu = Bed(grid, 3)
    cpu.pose.numpy()[1, 1] = [0, 0, 1.05, 0, 1, 0, 0]
    cpu.pose.numpy()[2, 1, 2] = -1.3
    cpu.h.numpy()[2] = -2
    cpu.c.numpy()[:2] = 0.0625
    cpu.v.numpy()[:, 1] = [0.2, -0.1, 0.3, 0.1, 0.5, -0.4]
    with wp.ScopedDevice("cuda:0"):
        gpu = Bed(grid, 3, "cuda:0")
        wp.copy(gpu.h, cpu.h)
        wp.copy(gpu.c, cpu.c)
        wp.copy(gpu.pose, cpu.pose)
        with wp.ScopedCapture() as capture:
            gpu.apply()
        for _ in range(2):
            wp.copy(gpu.v, cpu.v)
            cpu.apply()
            wp.capture_launch(capture.graph)
            np.testing.assert_allclose(cpu.h.numpy(), gpu.h.numpy(), atol=1e-6)
            np.testing.assert_allclose(cpu.c.numpy(), gpu.c.numpy(), atol=1e-6)
            np.testing.assert_allclose(cpu.f.numpy(), gpu.f.numpy(), rtol=2e-5, atol=0.02)
            np.testing.assert_allclose(
                cpu.shell.stored.numpy(), gpu.shell.stored.numpy(), rtol=2e-5, atol=1e-6
            )
            for bed in (cpu, gpu):
                bed.shell.reset(np.array([True, False, False]))
            cpu.v.numpy()[:, 1] *= -1


@pytest.mark.cuda
def test_cuda_contact_does_not_depend_on_who_does_the_work(grid):
    beds = [Bed(grid, 8, "cuda:0", workers=workers) for workers in (None, None, 3)]
    rng = np.random.default_rng(5)
    ground = rng.uniform(-0.1, 0.1, beds[0].h.shape)
    pose = np.zeros((8, 2, 7))
    pose[:, 1, 3:] = _turned(rng, 8)
    pose[:, 1, 2] = np.linspace(0, 1.4, 8)
    for bed in beds:
        bed.h.assign(ground)
        bed.pose.assign(pose)
    for _ in range(3):
        twist = np.zeros((8, 2, 6))
        twist[:, 1] = rng.uniform(-3, 3, (8, 6))
        for bed in beds:
            bed.v.assign(twist)
            bed.apply()
        assert all(bed.state() == beds[0].state() for bed in beds)
    assert beds[0].f.numpy().any()


def test_blade_holds_soil_back_where_no_panel_touches(grid):
    """The panels are lifted away, so only the blade stands in the bank."""
    held = []
    for height in (0.6, 3.0):
        bed = Bed(grid)
        bed.shell.points.numpy()[:, 2] -= 5
        bed.shell.enclose()
        h = bed.h.numpy()
        h[0, h.shape[1] // 2 :] = 0.2
        h[0, : h.shape[1] // 2] = -0.2
        bed.pose.numpy()[0, 1] = [0, 0, height, 0, 1, 0, 0]
        bed.apply()
        assert bed.shell.bed.count.numpy()[0] == 0
        held.append(bed.shell.bed.zone.numpy()[0].any())
    assert held == [True, False]
