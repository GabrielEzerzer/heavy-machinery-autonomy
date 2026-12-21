"""Bucket steel on a dry bed, independent of lip removal and payload forces."""

import os

import mujoco as mj
import numpy as np
import pytest

from hma.machine.kinematics import BOOM_PIVOT, inverse_kinematics
from hma.machine.mass import TUMBLER
from hma.world.articulation import articulated_model
from hma.world.drive import RADIUS

wp = pytest.importorskip("warp")


@pytest.fixture(scope="module", params=[0.1, 0.05])
def grid(request):
    return articulated_model(tracks=True, soil_dx=request.param), request.param


class Bed:
    def __init__(self, grid, count=1, device="cpu"):
        from hma.world.shell import Shell

        model, dx = grid
        self.shell = Shell(model, count, dx, model.opt.timestep, device)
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
    np.testing.assert_array_equal(bed.h.numpy(), 0)
    np.testing.assert_array_equal(bed.c.numpy(), 0)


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
        assert load[0] == 0
        recovered += load[1] * vz[1] * bed.shell.dt
        bed.pose.numpy()[:, 1, 2] += vz * bed.shell.dt
    assert 0 < recovered <= energy[1].sum() + 1e-4
    bed.shell.reset()
    np.testing.assert_array_equal(bed.shell.stored.numpy(), 0)
    with pytest.raises(ValueError):
        bed.shell.reset(np.array([True, False, False]))
    with pytest.raises(ValueError):
        bed.shell.reset(np.array([1, 0]))


@pytest.mark.skipif(os.environ.get("HMA_TEST_CUDA") != "1", reason="set HMA_TEST_CUDA=1")
def test_cuda_graph_matches_cpu(grid):
    cpu = Bed(grid, 3)
    cpu.pose.numpy()[1, 1] = [0, 0, 1.05, 0, 1, 0, 0]
    cpu.pose.numpy()[2, 1, 2] = -1.3
    cpu.h.numpy()[2] = -2
    cpu.v.numpy()[:, 1] = [0.2, -0.1, 0.3, 0.1, 0.5, -0.4]
    with wp.ScopedDevice("cuda:0"):
        gpu = Bed(grid, 3, "cuda:0")
        wp.copy(gpu.h, cpu.h)
        wp.copy(gpu.pose, cpu.pose)
        with wp.ScopedCapture() as capture:
            gpu.apply()
        for _ in range(2):
            wp.copy(gpu.v, cpu.v)
            cpu.apply()
            wp.capture_launch(capture.graph)
            np.testing.assert_allclose(cpu.f.numpy(), gpu.f.numpy(), rtol=2e-5, atol=0.02)
            np.testing.assert_allclose(
                cpu.shell.stored.numpy(), gpu.shell.stored.numpy(), rtol=2e-5, atol=1e-6
            )
            for bed in (cpu, gpu):
                bed.shell.reset(np.array([True, False, False]))
            cpu.v.numpy()[:, 1] *= -1
