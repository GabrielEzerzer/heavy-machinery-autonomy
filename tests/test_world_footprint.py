"""Dry track-bed mechanics, with native contacts disabled on the articulated machine."""

import os

import mujoco as mj
import numpy as np
import pytest

from hma.machine.mass import GAUGE, SHOE_WIDTH, TRACK_CHAINS, TRACK_HEIGHT, TUMBLER
from hma.world.articulation import articulated_model, joint_torques
from hma.world.drive import RADIUS, drive_torques
from hma.world.material import SAND, SOILS

wp = pytest.importorskip("warp")


class _Bed:
    def __init__(self, dx=0.1, hz=256, count=1, device="cpu", soil=SAND):
        from hma.world.footprint import Footprint

        n = round(20 / dx)
        self.tracks = Footprint(count, dx, 1 / hz, device, soil)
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


@pytest.mark.parametrize(("dx", "hz"), [(0.1, 256), (0.05, 512)])
def test_parked_belts_hold_below_yield_slide_above_it_and_roll_when_released(dx, hz):
    bed = _Bed(dx, hz, count=8)
    pose = bed.pose.numpy()[:, 0]
    velocity = bed.velocity.numpy()[:, 0, 3:]
    rollers = bed.v.numpy()[:, 10:]
    forces = bed.forces.numpy()
    pose[:, 6] = 1
    slope = np.radians([10, -10])
    pose[-2:, 4], pose[-2:, 6] = -np.sin(slope / 2), np.cos(slope / 2)
    h = bed.height.numpy()
    x = (np.arange(h.shape[1]) + 0.5 - h.shape[1] / 2) * dx
    h[-2:] = np.tan(slope)[:, None, None] * x[:, None]
    load = np.zeros_like(velocity)
    load[1:4, 0] = [10_000, -30_000, 80_000]
    load[4:6, 1] = [-10_000, 80_000]
    for i in range(3 * hz + hz // 4):
        if i == 2 * hz:
            start = pose[:, :2].copy()
        if i == 3 * hz:
            delta = pose[:, :2] - start
            assert np.max(np.abs(delta[[0, 1, 2, 4, 6, 7]])) < 0.0001
            assert abs(pose[0, 0]) < 0.0001
            assert 0 < pose[1, 0] < -pose[2, 0] < 0.01
            assert -0.01 < pose[4, 1] < 0
            assert delta[3, 0] > 0.5 and delta[5, 1] > 0.5
        bed.step()
        reaction = forces[:, :3] + (load if i >= hz else 0)
        velocity += (reaction / 12_000 - [0, 0, 9.81]) / hz
        if i >= 3 * hz:
            torque = forces[-2:, 10:].sum(axis=1, keepdims=True)
            rollers[-2:] += torque / (TRACK_CHAINS * RADIUS**2 * hz)
        pose[:, :3] += velocity / hz
    assert velocity[6, 0] < -0.25 and velocity[7, 0] > 0.25


@pytest.mark.parametrize("soil", [SAND, SOILS["clay"]])
def test_shear_is_bounded_and_passive_through_sliding_and_reversal(soil):
    bed = _Bed(soil=soil)
    bed.height.fill_(-0.5)
    bed.height.numpy()[0, 104, 109] = 0
    bed.pose.numpy()[0, 0, [2, 6]] = [-0.01, 1]
    bed.compaction.fill_(0.1)
    force = bed.forces.numpy()[0]
    slip = bed.velocity.numpy()[0, 0, 3:5]
    bound = (soil.friction * soil.stiffness * 0.01 + soil.cohesion) * 0.1**2
    work = 0.0
    for speed in [1.0] * 32 + [0.0, -0.01] + [-1.0] * 32:
        slip[:] = [0.6 * speed, 0.8 * speed]
        bed.step()
        assert force[2] == pytest.approx(soil.stiffness * 0.01 * 0.1**2, rel=2e-6)
        assert np.linalg.norm(force[:2]) <= bound + 0.001
        power = force[:2] @ slip
        if speed == 0:
            np.testing.assert_allclose(force[:2], -bound * np.array([0.6, 0.8]), atol=0.001)
        elif speed == -0.01:
            assert power > 0
        work += power / 256
        stretch = bed.tracks.history.numpy()[0, :, :, :3]
        energy = 0.25 * soil.stiffness * 0.1**2 * np.sum(stretch**2)
        assert work + energy <= 0.0001
    np.testing.assert_allclose(force[:2], bound * np.array([0.6, 0.8]), atol=0.001)


def test_shear_history_follows_columns_and_clears_on_lift_loss_of_load_and_reset():
    bed = _Bed(count=6)
    pose = bed.pose.numpy()[:, 0]
    pose[:, 2], pose[:, 6] = -0.01, 1
    bed.compaction.fill_(0.1)
    velocity = bed.velocity.numpy()[:, 0, 3:]
    velocity[:, 0] = 0.1
    bed.step()
    bed.tracks.reset(np.array([True, False, False, False, False, False]))
    velocity[:] = 0
    pose[1, 2] = 0.01
    velocity[2, 2] = 1
    pose[3, 0] = bed.tracks.history.shape[1] * bed.tracks.dx
    pose[4, 0] = -0.0001
    bed.step()
    force = bed.forces.numpy()[:, 0]
    np.testing.assert_allclose(force[:4], 0, atol=0.01)
    assert force[5] < -1000
    assert force[4] == pytest.approx(force[5], rel=0.01)
    pose[:, 0], pose[:, 2] = 0, -0.01
    velocity[:] = 0
    bed.step()
    np.testing.assert_allclose(force[:4], 0, atol=0.01)
    assert force[5] < -1000
    bed.tracks.reset()
    bed.step()
    np.testing.assert_allclose(force, 0, atol=0.01)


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
    flat_depth = (pressure - 1600 * 9.81) / 1.5e6 + pressure / 4e6
    for _ in range(2 * hz):
        bed.step()
        velocity[5] += (loads.sum() / kg - 9.81) / hz
        pose[2] += velocity[5] / hz
    np.testing.assert_allclose(loads, kg * 9.81 / 2, rtol=2e-4)
    assert abs(velocity[5]) < 0.0001
    assert 0.88 * flat_depth < -pose[2] < flat_depth
    compacted = bed.compaction.numpy()[0]
    plastic = (-4e6 * pose[2] - 1600 * 9.81) / 5.5e6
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
    bed = _Bed(count=7)
    pose = bed.pose.numpy()[:, 0]
    pose[:, 6] = 1
    pose[:, 2] = -0.02
    pose[3, 0] = 13
    pose[4, 2] = -1.95
    pose[5:, 2] = -2.2
    h = bed.height.numpy()
    h[1, 100:, 100:] = -0.4
    h[2] = -0.4
    h[4] = -1.9
    h[5] = -2.0
    h[6] = -2.1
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
    np.testing.assert_array_equal(bed.forces.numpy()[5:], 0)
    np.testing.assert_array_equal(loads[5:], 0)
    for _ in range(64):
        bed.step()
    c = bed.compaction.numpy()
    assert c[4].max() == pytest.approx(0.01, abs=1e-6)
    np.testing.assert_array_equal(c[1, 100:, 100:], 0)
    np.testing.assert_array_equal(c[5:], 0)
    np.testing.assert_allclose(h + c, before, atol=2e-7)
    pose[:, 2] = 0.05
    bed.step()
    np.testing.assert_array_equal(loads, 0)
    np.testing.assert_array_equal(bed.forces.numpy(), 0)


@pytest.mark.parametrize("sign", [-1, 1])
def test_vertical_face_resists_entry_and_reacts_on_belt(sign):
    bed = _Bed()
    bed.pose.numpy()[0, 0, 6] = 1
    bed.height.numpy()[0, 117 if sign > 0 else 82, 109] = 0.62
    bed.velocity.numpy()[0, 0, 3] = sign
    bed.v.numpy()[0, 10:] = sign / RADIUS
    bed.step()
    f = bed.forces.numpy()[0]
    assert sign * f[0] < 0 and f[2] > 0
    np.testing.assert_allclose(f[10:15], -sign * f[2] * RADIUS / 5, atol=0.001)
    np.testing.assert_array_equal(f[15:], 0)
    r = [sign * (TUMBLER + TRACK_HEIGHT / 2), 0.95, TRACK_HEIGHT / 2]
    np.testing.assert_allclose(f[3:6], np.cross(r, f[:3]), atol=0.002)


def test_inverted_tracks_contact_on_top_run_and_reverse_belt_direction():
    bed = _Bed(count=3)
    pose = bed.pose.numpy()[:, 0]
    pose[0, 6] = 1
    pose[1:, 3] = 1
    pose[:, 2] = [-0.01, TRACK_HEIGHT - 0.01, TRACK_HEIGHT + 0.01]
    bed.v.numpy()[:, 10:] = 1 / RADIUS
    bed.step()
    f = bed.forces.numpy()
    assert f[0, 0] > 0 and f[1, 0] < 0 and f[1, 2] > 0
    np.testing.assert_allclose(f[0, [0, 2]], f[1, [0, 2]] * [-1, 1], rtol=1e-5)
    np.testing.assert_allclose(f[0, 10:], f[1, 10:], rtol=1e-5)
    np.testing.assert_array_equal(f[2], 0)


@pytest.mark.parametrize("sign", [-1, 1])
def test_step_entry_pays_for_spring_energy(sign):
    bed = _Bed()
    pose = bed.pose.numpy()[0, 0]
    pose[6] = 1
    bed.velocity.numpy()[0, 0, 3] = sign
    v = bed.v.numpy()[0]
    v[0], v[10:] = sign, sign / RADIUS
    i = 100 if sign > 0 else 99
    bed.height.numpy()[0, i, 109] = 0.04
    bed.compaction.numpy()[0, i, 109] = 0.15
    work = 0.0
    for k in range(64):
        pose[0] = sign * (0.05 - TUMBLER - (64 - k) / 256)
        bed.step()
        work += bed.forces.numpy()[0] @ v / 256
    storage = 0.5 * 4e6 * 0.1**2 * 0.04**2
    assert work <= -storage


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize(("dx", "hz"), [(0.1, 256), (0.05, 512)])
def test_passive_loaded_coast_on_flat_grades_step_and_trench(sign, dx, hz):
    """Hold pitch fixed. Free the base in X and Z and the belts on precompressed soil."""
    bed = _Bed(dx, hz, count=5)
    pose = bed.pose.numpy()[:, 0]
    v = bed.v.numpy()
    h = bed.height.numpy()
    n = h.shape[1]
    x = sign * (np.arange(n) + 0.5 - n / 2) * dx
    angles = np.radians([0, 10, -10, 0, 0])
    c, s = np.cos(angles), np.sin(angles)
    h[:] = np.tan(angles)[:, None, None] * x[:, None]
    h[3, x > 1.7] = 0.04
    h[4, (x > 1.6) & (x < 2.2)] = -0.5
    bed.compaction.fill_(0.15)
    pose[:, 4], pose[:, 6] = -sign * np.sin(angles / 2), np.cos(angles / 2)
    pose[:, 2] = -0.01
    mass = 13_000
    speed = np.column_stack((sign * 1.5 * c, 1.5 * s, np.full(5, sign * 1.5)))
    y = (np.arange(n) + 0.5 - n / 2) * dx
    t = np.clip(0.5 + (SHOE_WIDTH / 2 - abs(abs(y) - GAUGE / 2)) / dx, 0, 1)
    area = dx**2 * (t**2 * (3 - 2 * t))
    mask = area > 0
    radius = TRACK_HEIGHT / 2

    def elastic():
        rx = x[None, :, None] - sign * pose[:, 0, None, None]
        rz = h[:, :, mask] - pose[:, 2, None, None]
        over = np.maximum(0, abs(rx * c[:, None, None] + rz * s[:, None, None]) - TUMBLER)
        below = radius + rx * s[:, None, None] - rz * c[:, None, None]
        depth = np.maximum(0, radius - np.hypot(over, below))
        return 0.5 * 4e6 * np.sum(depth**2 * area[mask], axis=(1, 2))

    initial = elastic()
    work = np.zeros(5)
    for _ in range(hz * 3 // 4):
        v[:, [0, 2]] = speed[:, :2]
        v[:, 10:] = speed[:, 2, None] / RADIUS
        bed.velocity.numpy()[:, 0, 3:] = v[:, :3]
        bed.step()
        f = bed.forces.numpy()
        reaction = np.column_stack((f[:, 0], f[:, 2], f[:, 10:].sum(axis=1) / RADIUS))
        delta = (reaction / [mass, mass, TRACK_CHAINS] - [0, 9.81, 0]) / hz
        work += np.sum(reaction * (speed + 0.5 * delta), axis=1) / hz
        speed += delta
        pose[:, [0, 2]] += speed[:, :2] / hz
        stretch = bed.tracks.history.numpy()[..., :3]
        shear = 0.25 * SAND.stiffness * dx**2 * np.sum(stretch**2, axis=(1, 2, 3))
        assert np.all(work + elastic() + shear <= initial + 0.01)
    flat, uphill, downhill, step, trench = sign * speed[:, 0]
    assert 0 < uphill < step < flat < downhill
    assert trench > 0 and sign * pose[4, 0] + TUMBLER > 2.2
    assert pose[1, 2] > 0.1 and pose[3, 2] > 0.0
    assert pose[4, 2] < pose[0, 2]


def test_second_rolling_pass_over_the_same_rut():
    bed = _Bed()
    pose = bed.pose.numpy()[0, 0]
    pose[2], pose[6] = -0.025, 1
    bed.velocity.numpy()[0, 0, 3] = 1
    bed.v.numpy()[0, 10:] = 1 / RADIUS
    force = bed.forces.numpy()[0]
    rut = bed.compaction.numpy()[0, 100, 109]
    for _ in range(2):
        work = 0.0
        for x in np.linspace(-2, 2, 1025):
            pose[0] = x
            bed.step()
            work += (force[0] + force[10:].sum() / RADIUS) / 256
        assert work < 0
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
    axis, tangent = rotation[:, 2], rotation[:, 0]
    z = 0.45 * s / c - 0.003
    r = np.array([0.45, 0.95, -z]) - 0.003 * c * axis
    bed.pose.numpy()[0, 0] = [0, 0, z, 0, np.sin(angle / 2), 0, np.cos(angle / 2)]
    bed.step()
    static = bed.forces.numpy()[0]
    np.testing.assert_allclose(static[:3], 4e6 * 0.01 * 0.003 * c * axis, atol=0.002)
    np.testing.assert_array_equal(static[10:], 0)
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
    np.testing.assert_allclose(result[10:15], -RADIUS * (force @ tangent) / 5, atol=0.001)
    patch = v[:3] + np.cross(omega, r)
    slip = patch - (patch @ axis) * axis - RADIUS * v[10:15].mean() * tangent
    normal = force @ axis
    bound = normal * np.tan(np.pi / 6)
    np.testing.assert_allclose(
        force - normal * axis, -bound * slip / np.linalg.norm(slip), atol=0.001
    )
    power = result @ v
    assert power == pytest.approx(force @ slip + normal * (patch @ axis), abs=0.001)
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
    assert np.linalg.norm(data.qpos[:2]) < 0.002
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
        if not pit:
            assert np.ptp(np.array(runs)[:, -1]) < 0.015
            runs = [run[:-1] for run in runs]
        assert np.max(np.ptp(runs, axis=0)) < 0.005


@pytest.mark.skipif(os.environ.get("HMA_TEST_CUDA") != "1", reason="set HMA_TEST_CUDA=1")
def test_cuda_graph_matches_cpu():
    cpu = _Bed(count=7)
    pose = cpu.pose.numpy()[:, 0]
    pose[:, 6] = 1
    pose[:, 2] = [-0.025, -0.01, 0.01, -0.01, -0.01, -2.1, TRACK_HEIGHT - 0.01]
    pose[3, [4, 6]] = [-np.sin(np.pi / 36), np.cos(np.pi / 36)]
    pose[6, [3, 6]] = [1, 0]
    h = cpu.height.numpy()
    h[3] = np.tan(np.pi / 18) * (np.arange(200)[:, None] - 99.5) * 0.1
    h[4, :84] = 0.12
    h[5] = -2
    cpu.velocity.numpy()[:3, 0, 2] = [0.3, -0.5, 0.7]
    cpu.velocity.numpy()[3:, 0, 3] = [1, -1, 1, -1]
    cpu.v.numpy()[:, 10:] = np.linspace(-2, 3, 10)
    with wp.ScopedDevice("cuda:0"):
        gpu = _Bed(count=7, device="cuda:0")
        for attr in ("pose", "velocity", "v", "height"):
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
        history = gpu.tracks.history.numpy()
        np.testing.assert_allclose(cpu.tracks.history.numpy()[..., :3], history[..., :3], atol=1e-7)
        selected = np.arange(7) % 2 == 0
        gpu.tracks.reset(selected)
        after = gpu.tracks.history.numpy()
        np.testing.assert_array_equal(after[selected], 0)
        np.testing.assert_array_equal(after[~selected], history[~selected])
