"""Compliant contacts allow 1 mm at rest, 2 mm in motion and four steps of friction impulse.
Float32 tolerances allow 5 ppm momentum loss in one impact and 1e-4 drift over 640 steps.
"""

import os

import mujoco
import numpy as np
import pytest

from hma.world.physics import World

CUDA = os.environ.get("HMA_TEST_CUDA") == "1"
G = 9.81


@pytest.fixture(params=["cpu", "cuda:0"] if CUDA else ["cpu"])
def device(request):
    return request.param


def test_empty_is_only_a_ground_plane(device):
    world = World(device=device)
    m, d = world.model, world.data
    assert m.nbody == 1 and m.ngeom == 1 and m.nv == 0
    ground = m.geom("ground")
    assert ground.type[0] == mujoco.mjtGeom.mjGEOM_PLANE
    np.testing.assert_array_equal(ground.pos, [0.5, 0.5, 0])
    np.testing.assert_array_equal(ground.quat, [1, 0, 0, 0])
    world.step()
    world.step(7)
    assert d.time == 8 * m.opt.timestep
    world.reset()
    assert d.time == 0


@pytest.mark.parametrize("scene", ["drop", "slide", "collision"])
def test_reset_restores_pose_velocity_and_next_step(scene, device):
    world = World(scene, device=device)
    d = world.data
    initial = d.qpos.copy(), d.qvel.copy(), d.xpos.copy()
    world.step()
    first = d.qpos.copy(), d.qvel.copy()
    world.step(255)
    world.reset()
    assert d.time == 0
    for actual, expected in zip((d.qpos, d.qvel, d.xpos), initial, strict=True):
        np.testing.assert_array_equal(actual, expected)
    world.step()
    assert d.time == world.model.opt.timestep
    np.testing.assert_array_equal(d.qpos, first[0])
    np.testing.assert_array_equal(d.qvel, first[1])


def test_free_fall_then_ground_support(device):
    world = World("drop", device=device)
    m, d = world.model, world.data
    world.step(128)
    assert d.time == 0.5
    assert d.ncon == 0
    euler_bias = G * d.time * m.opt.timestep / 2
    float32_roundoff = 128 * float(np.finfo(np.float32).eps) * 5
    height = 2.5 - G * d.time**2 / 2
    assert d.qpos[2] == pytest.approx(height - euler_bias, abs=float32_roundoff)
    assert d.qvel[2] == pytest.approx(-G * d.time, abs=float32_roundoff)
    np.testing.assert_array_equal(d.body("ball").xpos, d.qpos[:3])
    world.step(128)
    assert d.ncon == 1
    assert m.geom("ground").id in d.contact[0].geom
    assert d.qpos[2] == pytest.approx(0.3, abs=0.001)
    assert abs(d.qvel[2]) < 0.001


def test_slide_follows_coulomb_friction_and_stops(device):
    world = World("slide", device=device)
    m, d = world.model, world.data
    x0, speed, deceleration = -1.25, 2.5, 0.125 * G
    one_step_distance = speed * m.opt.timestep
    contact_speed_tolerance = 4 * deceleration * m.opt.timestep
    for _ in range(3):
        world.step(128)
        t = d.time
        distance = speed * t - deceleration * t**2 / 2
        assert d.qpos[0] - x0 == pytest.approx(distance, abs=one_step_distance)
        assert d.qvel[0] == pytest.approx(speed - deceleration * t, abs=contact_speed_tolerance)
        assert d.qpos[2] == pytest.approx(0.25, abs=0.002)
    world.step(256)
    stop_distance = speed**2 / (2 * deceleration)
    assert d.qpos[0] - x0 == pytest.approx(stop_distance, abs=one_step_distance)
    assert abs(d.qvel[0]) < 0.001
    assert d.qpos[2] == pytest.approx(0.25, abs=0.001)
    assert d.ncon == 4


def test_frictionless_impact_transfers_momentum_at_contact(device):
    world = World("collision", device=device)
    m, d = world.model, world.data
    masses = m.body_mass[1:]
    momentum = masses @ d.qvel[::6]
    ground = m.geom("ground").id
    impact_time = (1.75 - 2 * 0.375) / 2
    world.step(round(impact_time / m.opt.timestep) - 1)
    assert all(ground in c.geom for c in d.contact)
    np.testing.assert_allclose(d.qvel[::6], [2, 0], atol=1e-5)
    world.step(2)
    assert any(ground not in c.geom for c in d.contact)
    world.step(31)
    striker, target = d.qvel[::6]
    assert 0 < striker < target < 2
    assert d.qpos[7] - d.qpos[0] > 0.75
    assert masses @ d.qvel[::6] == pytest.approx(momentum, abs=1e-5)


def test_rejects_bad_inputs_before_advancing():
    with pytest.raises(ValueError, match="scene"):
        World("unknown")
    with pytest.raises(ValueError, match="cuda"):
        World(device="auto")
    with pytest.raises(ValueError, match="support"):
        World("drop", device="cpu", side_reach=True)
    for timestep in (True, "0.01", 1j, 0, -1, np.inf, np.nan):
        with pytest.raises(ValueError, match="timestep"):
            World(device="cpu", timestep=timestep)
    world = World(device="cpu")
    for count in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="positive integer"):
            world.step(count)
    assert world.data.time == 0


@pytest.mark.skipif(not CUDA, reason="set HMA_TEST_CUDA=1 for the local GPU gate")
@pytest.mark.parametrize("scene", ["drop", "slide", "collision"])
def test_cuda_matches_cpu_before_and_after_contact(scene):
    gpu, cpu = World(scene), World(scene, device="cpu")
    assert gpu._cuda.data.qpos.device.is_cuda
    for count in (64, 96, 480):
        gpu.step(count)
        cpu.step(count)
        assert gpu.data.time == cpu.data.time
        np.testing.assert_allclose(gpu.data.qpos, cpu.data.qpos, atol=1e-4)
        np.testing.assert_allclose(gpu.data.qvel, cpu.data.qvel, atol=1e-4)
