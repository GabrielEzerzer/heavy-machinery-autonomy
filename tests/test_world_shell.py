"""Bucket steel on a dry bed, independent of lip removal and payload forces."""

import os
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
    def __init__(self, grid, count=1, device="cpu", soil=SAND, **options):
        from hma.world.shell import Shell

        model, dx = grid
        self.shell = Shell(model, count, dx, model.opt.timestep, device, soil, **options)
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
    model, dx = grid
    bed = Bed(grid, 3)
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
        pose[:, :2] += velocity * bed.shell.dt
        p = pose[:, None, :3] + steel
        index = p[:, :, :2] / dx + 0.5 * (h.shape[1] - 1)
        i, j = index.astype(int).transpose(2, 0, 1)
        a, b = (index % 1).transpose(2, 0, 1)
        w = np.arange(len(h))[:, None]
        left = (1 - b) * h[w, i, j] + b * h[w, i, j + 1]
        right = (1 - b) * h[w, i + 1, j] + b * h[w, i + 1, j + 1]
        assert np.max((1 - a) * left + a * right - p[:, :, 2]) < 0.05
    delta = (h - initial) * SAND.density * dx**2
    np.testing.assert_allclose(delta.sum(axis=(1, 2)), 0, atol=1e-4)
    assert np.all(work > (delta * (h + initial) * 4.905).sum(axis=(1, 2)))


def test_lifting_compacted_soil_costs_work_and_downhill_flow_cannot_drive_tool(grid):
    _, dx = grid
    costs = []
    for soil in (SAND, replace(SAND, density=2 * SAND.density)):
        bed = Bed(grid, 2, soil=soil)
        h, c = bed.h.numpy(), bed.c.numpy()
        edge = h.shape[2] // 2 + round(0.6 / dx)
        h[0, :, edge:] = 0.5
        h[1, :, edge:] = -0.5
        c.fill(0.125)
        initial = h.astype(float)
        mass = initial + 2 + c
        bed.v.numpy()[:, 1, 4] = 0.5
        bed.apply()
        after = h.astype(float) + 2 + c
        kg = SAND.density * dx**2
        np.testing.assert_allclose((after - mass).sum(axis=(1, 2)) * kg, 0, atol=1e-4)
        assert 0 < c.min() < 0.125
        energy = after * (h.astype(float) - 2.0) - mass * (initial - 2.0)
        rise = energy.sum(axis=(1, 2)) * kg * 9.81 / 2
        assert rise[0] > 0 > rise[1]
        costs.append(-bed.f.numpy()[:, 1, 4] * bed.shell.dt * 0.5)
        assert (costs[-1] > 0).all()
    np.testing.assert_allclose(costs[1] - costs[0], rise.clip(min=0), atol=1e-4)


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
    bed.shell.areas.numpy()[0] = [0, 0, -1]
    bed.pose.numpy()[:, 1] = [0, 0, -0.02, 0, 0, 0, 1]
    h = bed.h.numpy()
    h[1, :, : h.shape[2] // 2] = -0.1
    h[2, :, : h.shape[2] // 2] = -0.5
    for speed in (0, -0.1):
        bed.v.numpy()[:, 1, 5] = speed
        bed.apply()
        load = bed.f.numpy()[:, 1, 5]
        assert load[0] >= SAND.stiffness * 0.02
        np.testing.assert_allclose(load[1:], load[0] / 2, rtol=1e-6)


def test_drag_caps_each_column_before_averaging(grid):
    bed = Bed(grid, 4)
    bed.shell.points.zero_()
    bed.shell.areas.zero_()
    bed.shell.areas.numpy()[0] = [0, 1, 0]
    bed.pose.numpy()[:, 1] = [0, -bed.shell.dt, 0, 0, 0, 0, 1]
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


def test_relief_stops_at_yield_on_a_half_buried_patch(grid):
    _, dx = grid
    bed = Bed(grid)
    bed.shell.points.zero_()
    bed.shell.areas.zero_()
    bed.shell.areas.numpy()[0] = [0, 0, -1]
    bed.pose.numpy()[0, 1] = [0, dx / 2 - bed.shell.dt, 0, 0, 0, 0, 1]
    bed.v.numpy()[0, 1, 4] = 1
    h = bed.h.numpy()[0]
    mid = len(h) // 2
    h[mid:] = 0.051
    bed.apply()
    assert h[mid, mid] / 2 == pytest.approx(0.025, abs=1e-7)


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
    for z in (3, 0.75):
        for bed in (used, fresh):
            bed.pose.numpy()[0, 1, 2] = z
            bed.v.numpy()[:, 1, 3:] = [1, 0, -0.5]
            bed.apply()
        for a, b in (
            (used.h, fresh.h),
            (used.c, fresh.c),
            (used.f, fresh.f),
            (used.shell.stored, fresh.shell.stored),
        ):
            assert a.numpy().tobytes() == b.numpy().tobytes()


@pytest.mark.parametrize("mask", [None, [True, False]])
@pytest.mark.parametrize(
    "parallel, prior, stop",
    [
        (False, 0, None),
        (False, 1, "_contact"),
        (False, 0, "_push"),
        (False, 0, "_commit"),
        (True, 0, None),
        (True, 1, "_rank"),
        (True, 0, "_push"),
        (True, 0, "_commit"),
    ],
)
def test_reset_after_an_interrupted_step_leaves_nothing_to_replay(
    grid, monkeypatch, parallel, prior, stop, mask
):
    from hma.world import shell

    launch = wp.launch

    def interrupted(kernel, *args, **kwargs):
        if kernel is getattr(shell, stop):
            raise KeyboardInterrupt
        return launch(kernel, *args, **kwargs)

    used, fresh = (Bed(grid, 2, parallel=parallel) for _ in range(2))
    used.v.numpy()[:, 1, 3:] = [0, 1, -0.5]
    for _ in range(prior):
        used.apply()
    if stop is None:
        used.apply()
    else:
        with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
            patch.setattr(wp, "launch", interrupted)
            used.apply()
    if stop in ("_push", "_commit"):
        assert used.shell.bed.flow.numpy().any(axis=(1, 2, 3)).all()
    if stop == "_rank":
        assert used.shell.work.hits.numpy().any(axis=(1, 2)).all()
    energy = used.shell.stored.numpy().copy()
    assert energy.any(axis=1).all()
    chosen = np.array([True, True] if mask is None else mask)
    energy[chosen] = 0
    used.shell.reset(None if mask is None else chosen)
    np.testing.assert_array_equal(used.shell.stored.numpy(), energy)
    if parallel:
        assert not used.shell.work.hits.numpy().any()
    fresh.h.assign(used.h)
    fresh.c.assign(used.c)
    for z, velocity in ((3, [1, 0, -0.5]), (0.75, [0, 0, 0.1]), (0.75, [1, 0, -0.5])):
        for bed in (used, fresh):
            bed.pose.numpy()[~chosen, 1, 2] = z
            bed.v.numpy()[:, 1, 3:] = velocity
            bed.apply()
        for a, b in (
            (used.h, fresh.h),
            (used.c, fresh.c),
            (used.f, fresh.f),
            (used.shell.stored, fresh.shell.stored),
        ):
            assert a.numpy().tobytes() == b.numpy().tobytes()


CUDA = pytest.param(
    "cuda:0",
    marks=pytest.mark.skipif(os.environ.get("HMA_TEST_CUDA") != "1", reason="set HMA_TEST_CUDA=1"),
)


@pytest.mark.parametrize("device", ["cpu", CUDA])
@pytest.mark.parametrize("name", ["sand", "clay"])
def test_parallel_contact_repeats_the_serial_sums_bit_for_bit(grid, name, device):
    rng = np.random.default_rng(7)
    count = 6
    options = [dict(parallel=False), dict(parallel=True), dict(parallel=True, rows=90)]
    beds = [Bed(grid, count, device, SOILS[name], **o) for o in options]
    shape = beds[0].h.shape
    h = 0.05 * rng.standard_normal((count, 1, 1)) + 0.01 * rng.standard_normal(shape)
    h[4] = -2
    c = np.where(rng.random((count, 1, 1)) < 0.5, 0.06 * rng.random(shape), 0)
    pose = np.zeros((count, 2, 7))
    pose[:, :, 6] = 1
    pose[:, 1, :2] = rng.uniform(-3, 3, (count, 2))
    pose[1, 1, 0] = 9.7
    pose[:, 1, 2] = [0.7, 0.75, 0.3, 0.72, 0.5, 2.5]
    pose[:, 1, 3:] = [0, -np.sqrt(0.5), 0, np.sqrt(0.5)]
    pose[2, 1, 3:] = [0, 1, 0, 0]
    twist = rng.uniform(-1, 1, (count, 2, 6))
    for bed in beds:
        bed.h.assign(h)
        bed.c.assign(c)
    touched = most = pressed = 0
    for step in range(8):
        if step == 5:
            pose[0, 1, 2] += 2
            for bed in beds:
                bed.shell.reset(np.arange(count) == 3)
        for bed in beds:
            bed.pose.assign(pose)
            bed.v.assign(twist)
            bed.apply()
        read = [(b.f, b.h, b.c, b.shell.stored, b.shell.bed.has_stored) for b in beds]
        serial, *others = ([a.numpy().tobytes() for a in arrays] for arrays in read)
        for other in others:
            assert other == serial, step
        for bed in beds[1:]:
            assert not bed.shell.work.hits.numpy().any()
        touched += np.any(beds[0].f.numpy()[:, 1], axis=1)
        pressed += beds[0].shell.stored.numpy().any(axis=1)
        most = max(most, beds[1].shell.work.count.numpy().max())
        pose[:, 1, :3] += twist[:, 1, 3:] * beds[0].shell.dt
        twist[:, 1, 3:] *= rng.choice([-1, 1], (count, 3), p=[0.2, 0.8])
    assert np.all(touched[[0, 1, 2, 3]] > 0) and not touched[4:].any()
    assert (
        most > 90
        and pressed[1:4].all()
        and np.any(beds[0].h.numpy()[:4] != h[:4].astype(np.float32))
    )


def _read(bed, world):
    shell = bed.shell
    arrays = bed.f, bed.h, bed.c, shell.stored, shell.bed.has_stored, shell.bed.chunk_stored
    return [a.numpy()[world].tobytes() for a in arrays]


@pytest.mark.parametrize("device", ["cpu", CUDA])
def test_parallel_contact_repeats_after_reset_and_empties_a_lifted_bucket(grid, device):
    pose = np.zeros((4, 2, 7))
    pose[:, :, 6] = 1
    pose[:, 1, 2] = [0.75, 0.75, 0.75, 2.5]
    pose[:, 1, 3:] = [0, -np.sqrt(0.5), 0, np.sqrt(0.5)]
    lifted = pose.copy()
    lifted[2, 1, 2] += 2
    twist = np.zeros((4, 2, 6))
    twist[:, 1, 5] = -0.5
    runs = []
    for parallel in (False, True):
        bed = Bed(grid, 4, device, parallel=parallel)
        shell, state = bed.shell, bed.shell.bed
        memory = shell.stored, state.has_stored, state.chunk_stored
        bed.v.assign(twist)
        bed.pose.assign(pose)
        bed.apply()
        assert state.active.numpy().tolist() == [1, 1, 1, 0]
        assert shell.stored.numpy().any(axis=1).tolist() == [True, True, True, False]
        first = [_read(bed, w) for w in range(4)]

        shell.reset(np.arange(4) == 0)
        assert not any(a.numpy()[0].any() for a in memory)
        assert [_read(bed, w) for w in (1, 2, 3)] == first[1:]

        ground = bed.h.numpy().copy()
        ground[0] = 0
        bed.h.assign(ground)
        bed.pose.assign(lifted)
        bed.apply()
        assert state.active.numpy().tolist() == [1, 1, 2, 0]
        assert _read(bed, 0) == first[0]
        assert not bed.f.numpy()[2:].any()
        assert not any(a.numpy()[2:].any() for a in memory)
        second = [_read(bed, w) for w in range(4)]
        bed.apply()
        assert state.active.numpy().tolist() == [1, 1, 0, 0]
        third = [_read(bed, w) for w in range(4)]

        shell.reset()
        assert not any(a.numpy().any() for a in memory)
        bed.h.zero_()
        bed.pose.assign(pose)
        bed.apply()
        assert [_read(bed, w) for w in range(4)] == first
        runs.append((first, second, third))
        if parallel:
            assert not shell.work.hits.numpy().any()
    assert runs[0] == runs[1]


@pytest.mark.skipif(os.environ.get("HMA_TEST_CUDA") != "1", reason="set HMA_TEST_CUDA=1")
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
