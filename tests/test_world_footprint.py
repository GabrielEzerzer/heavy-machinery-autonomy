"""Dry track-bed mechanics, with native contacts disabled on the articulated machine."""

import os

import mujoco as mj
import numpy as np
import pytest

from hma.machine.mass import GAUGE, SHOE_WIDTH, TUMBLER
from hma.world.articulation import articulated_model, joint_torques
from hma.world.drive import RADIUS, drive_torques

wp = pytest.importorskip("warp")


class _Bed:
    def __init__(self, dx=0.1, hz=256, count=1, device="cpu"):
        from hma.world.footprint import Footprint

        n = round(20 / dx)
        self.tracks = Footprint(count, dx, 1 / hz, device)
        self.height = wp.zeros((count, n, n), dtype=float, device=device)
        self.compaction = wp.zeros_like(self.height)
        self.pose = wp.zeros((count, 2), dtype=wp.transform, device=device)
        self.velocity = wp.zeros((count, 2), dtype=wp.spatial_vector, device=device)
        self.v = wp.zeros((count, 20), dtype=float, device=device)
        self.forces = wp.zeros_like(self.v)

    def step(self):
        self.forces.zero_()
        self.tracks.apply(
            self.height, self.compaction, self.pose, self.velocity, self.v, self.forces
        )


@pytest.mark.parametrize("dx", [0.1, 0.05])
@pytest.mark.parametrize("hz", [256, 512])
def test_loaded_plates_settle_to_hardened_yield_and_retrace(dx, hz):
    bed = _Bed(dx, hz)
    pose = bed.pose.numpy()[0, 0]
    pose[6] = 1
    velocity = bed.velocity.numpy()[0, 0]
    loads = bed.tracks.loads.numpy()[0]
    kg = 12_000
    pressure = kg * 9.81 / (4 * TUMBLER * SHOE_WIDTH)
    plastic = (pressure - 1600 * 9.81) / 1.5e6
    depth = plastic + pressure / 4e6
    for _ in range(2 * hz):
        bed.step()
        velocity[5] += (loads.sum() / kg - 9.81) / hz
        pose[2] += velocity[5] / hz
    np.testing.assert_allclose(loads, kg * 9.81 / 2, rtol=2e-4)
    assert abs(velocity[5]) < 0.0001
    assert -pose[2] == pytest.approx(depth, abs=0.0001)
    compacted = bed.compaction.numpy()[0]
    assert compacted.max() == pytest.approx(plastic, abs=0.0001)
    before = compacted.copy()
    pose[0] = 4
    bed.step()
    fresh = loads.sum()
    pose[0] = 0
    bed.step()
    assert 0 < loads.sum() < fresh
    n = len(before)
    assert np.max((compacted - before)[: n // 2]) < 0.00001
    np.testing.assert_array_equal(bed.height.numpy()[0], -compacted)


def test_missing_support_uneven_ground_and_bulk_limit():
    bed = _Bed(count=5)
    pose = bed.pose.numpy()[:, 0]
    pose[:, 6] = 1
    pose[:, 2] = -0.02
    pose[3, 0] = 13
    pose[4, 2] = -1.95
    h = bed.height.numpy()
    h[1, 100:, 100:] = -0.4
    h[2] = -0.4
    h[4] = -1.9
    before = h.copy()
    bed.velocity.numpy()[:, 0, 5] = -1
    bed.step()
    loads = bed.tracks.loads.numpy()
    full = loads[0, 0]
    assert full > 0
    np.testing.assert_allclose(loads[1], [full / 2, full], rtol=1e-6)
    assert bed.forces.numpy()[1, 4] > 0
    np.testing.assert_array_equal(bed.forces.numpy()[2:4], 0)
    np.testing.assert_array_equal(loads[2:4], 0)
    for _ in range(64):
        bed.step()
    c = bed.compaction.numpy()
    assert c[4].max() == pytest.approx(0.01, abs=1e-6)
    np.testing.assert_array_equal(c[1, 100:, 100:], 0)
    np.testing.assert_allclose(h + c, before, atol=2e-7)
    pose[:, 2] = 0.05
    bed.step()
    np.testing.assert_array_equal(loads, 0)
    np.testing.assert_array_equal(bed.forces.numpy(), 0)


def test_second_rolling_pass_over_the_same_rut():
    bed = _Bed()
    pose = bed.pose.numpy()[0, 0]
    pose[2], pose[6] = -0.025, 1
    bed.velocity.numpy()[0, 0, 3] = 1
    bed.v.numpy()[0, 10:] = 1 / RADIUS
    force = bed.forces.numpy()[0]
    rut = bed.compaction.numpy()[0, 100, 109]
    for _ in range(2):
        for x in np.linspace(-2, 2, 1025):
            pose[0] = x
            bed.step()
            assert abs(force[0]) < 0.02
        depth = bed.compaction.numpy()[0, 100, 109]
        assert depth == pytest.approx((4e6 * 0.025 - 1600 * 9.81) / 5.5e6, abs=1e-6)
        if rut:
            assert depth == rut
        rut = depth
    np.testing.assert_array_equal(bed.height.numpy(), -bed.compaction.numpy())


def test_tilted_single_patch_slip_torque_and_virtual_work():
    bed = _Bed()
    bed.height.fill_(-0.5)
    bed.height.numpy()[0, 104, 109] = 0
    angle = 0.12
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    r = np.array([0.45, 0.95, -0.45 * s / c])
    bed.pose.numpy()[0, 0] = [0, 0, -r[2] - 0.01, 0, np.sin(angle / 2), 0, np.cos(angle / 2)]
    bed.step()
    np.testing.assert_array_equal(bed.forces.numpy()[0, [0, 1, *range(10, 20)]], 0)
    v = bed.v.numpy()[0]
    v[:6] = [0.3, -0.5, -0.1, -0.1, 0.2, 0.7]
    v[10:15] = [1, 2, 3, 4, 5]
    omega = rotation @ v[3:6]
    bed.velocity.numpy()[0, 0] = [*omega, *v[:3]]
    prior = np.arange(20, dtype=np.float32)
    bed.forces.numpy()[0] = prior
    bed.tracks.apply(bed.height, bed.compaction, bed.pose, bed.velocity, bed.v, bed.forces)
    result = bed.forces.numpy()[0] - prior
    force = result[:3]
    np.testing.assert_array_equal(result[6:10], 0)
    np.testing.assert_array_equal(result[15:], 0)
    np.testing.assert_allclose(result[3:6], rotation.T @ np.cross(r, force), atol=0.001)
    np.testing.assert_allclose(result[10:15], -RADIUS * c * force[0] / 5, rtol=1e-6)
    patch = v[:3] + np.cross(omega, r)
    slip = patch[:2] - RADIUS * v[10:15].mean() * rotation[:2, 0]
    bound = force[2] * np.tan(np.pi / 6)
    np.testing.assert_allclose(force[:2], -bound * slip / np.linalg.norm(slip), rtol=1e-5)
    power = result @ v
    assert power == pytest.approx(force[:2] @ slip + force[2] * patch[2], abs=0.001)
    assert power < 0


def _machine_run(model, dx, hz, pit=False):
    model.opt.timestep = 1 / hz
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, 0)
    bed = _Bed(dx, hz)
    if pit:
        data.qpos[7] = np.pi / 2
        bed.height.fill_(-0.45)
    target = data.qpos[7:11].copy()
    mj.mj_forward(model, data)
    pose = bed.pose.numpy()[0, 0]
    velocity = bed.velocity.numpy()[0, 0]
    v = bed.v.numpy()[0]
    force = bed.forces.numpy()[0]
    loads = bed.tracks.loads.numpy()[0]
    rotation = data.body("base").xmat.reshape(3, 3)

    def advance(left, right, seconds):
        for _ in range(round(hz * seconds)):
            data.ctrl[:4] = joint_torques(model, data, target)
            data.ctrl[4:] = drive_torques(model, data, left, right)
            pose[:3], pose[3:6], pose[6] = data.qpos[:3], data.qpos[4:7], data.qpos[3]
            v[:] = data.qvel
            velocity[:3] = rotation @ v[3:6]
            velocity[3:] = v[:3]
            bed.step()
            if pit:
                for side, sign in enumerate((1, -1)):
                    z = pose[2] + sign * rotation[2, 1] * GAUGE / 2
                    z -= abs(rotation[2, 0]) * (TUMBLER + dx / 2)
                    z -= abs(rotation[2, 1]) * (SHOE_WIDTH + dx) / 2
                    if z > -0.45:
                        assert loads[side] == 0
            data.qfrc_applied[:] = force
            mj.mj_step(model, data)
            mj.mj_forward(model, data)
            assert data.ncon == 0

    if pit:
        advance(0, 0, 0.25)
        assert loads[0] > 0 and loads[1] == 0
        assert data.qpos[2] < -0.3
    advance(0, 0, 1.5)
    z = data.qpos[2]
    share = loads[0] / loads.sum()
    expected = 0.5 + (data.subtree_com[0, 1] - data.qpos[1]) / GAUGE
    assert loads.sum() == pytest.approx(model.body_mass.sum() * 9.81, rel=0.001)
    assert share == pytest.approx(expected, abs=0.01 if pit else 0.002)
    assert abs(data.qvel[2]) < 0.001
    if pit:
        assert -0.55 < z < -0.45 and share > 0.5
        return z, share
    assert -0.05 < z < -0.01 and share < 0.5
    assert np.linalg.norm(data.qpos[:2]) < 0.0001
    advance(1, 1, 1)
    speed, travel = data.qvel[0], data.qpos[0]
    assert speed == pytest.approx(1, abs=0.02) and travel > 0.7
    advance(0, 0, 1)
    braking = data.qpos[0] - travel
    assert 0 < braking < 0.3 and abs(data.qvel[0]) < 0.01
    advance(-1, 1, 1.5)
    yaw = 2 * np.arctan2(data.qpos[6], data.qpos[3])
    assert 0.2 < yaw < 1 and data.qvel[5] > 0.2
    return z, share, speed, travel, braking, yaw


def test_articulated_settlement_travel_braking_turn_and_pit_refinement():
    model = articulated_model(tracks=True)
    model.opt.disableflags |= mj.mjtDisableBit.mjDSBL_CONTACT
    for pit in (False, True):
        runs = [_machine_run(model, dx, hz, pit) for dx in (0.1, 0.05) for hz in (256, 512)]
        assert np.max(np.ptp(runs, axis=0)) < 0.005


@pytest.mark.skipif(os.environ.get("HMA_TEST_CUDA") != "1", reason="set HMA_TEST_CUDA=1")
def test_cuda_graph_matches_cpu():
    cpu = _Bed(count=3)
    cpu.pose.numpy()[:, 0, 6] = 1
    cpu.pose.numpy()[:, 0, 2] = [-0.025, -0.01, 0.01]
    cpu.velocity.numpy()[:, 0, 2] = [0.3, -0.5, 0.7]
    cpu.v.numpy()[:, 10:] = np.linspace(-2, 3, 10)
    with wp.ScopedDevice("cuda:0"):
        gpu = _Bed(count=3, device="cuda:0")
        for attr in ("pose", "velocity", "v"):
            wp.copy(getattr(gpu, attr), getattr(cpu, attr))
        with wp.ScopedCapture() as capture:
            gpu.step()
        for _ in range(32):
            cpu.step()
            wp.capture_launch(capture.graph)
        for attr in ("height", "compaction"):
            np.testing.assert_allclose(
                getattr(cpu, attr).numpy(), getattr(gpu, attr).numpy(), atol=1e-7
            )
        np.testing.assert_allclose(cpu.forces.numpy(), gpu.forces.numpy(), atol=0.01, rtol=1e-5)
        np.testing.assert_allclose(cpu.tracks.loads.numpy(), gpu.tracks.loads.numpy(), rtol=1e-5)
