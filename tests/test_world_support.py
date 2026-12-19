"""Allow 1 mm of settled contact compliance and centre-of-pressure error.
Bound impact by one step of free travel plus the critically damped peak v*tau/e.
Use the other scenes' 1e-4 state tolerance for float32 drift and device agreement."""

import os

import mujoco as mj
import numpy as np
import pytest

from hma.machine.mass import GAUGE, SHOE_WIDTH, TUMBLER
from hma.world.balance import locked_mass
from hma.world.excavator import POSES, Excavator
from hma.world.physics import World
from hma.world.support import reactions

G, HEIGHT, WEIGHT = 9.81, 0.02, 117_720
IMPACT = np.sqrt(2 * HEIGHT / G)
MM = 0.001
FORCE_TOL = WEIGHT * MM / GAUGE


@pytest.mark.parametrize("side_reach", [False, True])
def test_locked_machine_matches_inspector(side_reach):
    rig = Excavator()
    if side_reach:
        assert rig.pose(np.radians((90, *POSES["Reach"][1:])))
    solid = locked_mass(rig.model, rig.data)
    world = World("support", device="cpu", side_reach=side_reach)
    m, d = world.model, world.data
    assert world.scene == "support" and m.opt.timestep == 1 / 256
    assert m.njnt == 1 and m.jnt_type[0] == mj.mjtJoint.mjJNT_FREE
    assert m.nmocap == m.neq == m.nu == 0
    base = m.body("base")
    assert np.all(m.body_weldid[1:] == base.id)
    assert base.mass[0] == pytest.approx(12_000)
    np.testing.assert_allclose(base.ipos, solid.com)
    axes = d.body("base").ximat.reshape(3, 3)
    np.testing.assert_allclose(axes @ np.diag(base.inertia) @ axes.T, solid.inertia, atol=1e-6)
    moving = m.geom_group == 0
    static = rig.model.geom_group == 0
    np.testing.assert_array_equal(m.geom_dataid[moving], rig.model.geom_dataid[static])
    np.testing.assert_array_equal(m.geom_matid[moving], rig.model.geom_matid[static])
    np.testing.assert_allclose(
        d.geom_xpos[moving] - [0, 0, HEIGHT], rig.data.geom_xpos[static], atol=1e-10
    )
    np.testing.assert_allclose(d.geom_xmat[moving], rig.data.geom_xmat[static], atol=1e-10)
    active = np.flatnonzero(m.geom_contype | m.geom_conaffinity)
    assert {m.geom(i).name for i in active} == {"ground", "left_sole", "right_sole"}
    for name, sign in (("left_sole", 1), ("right_sole", -1)):
        sole = m.geom(name)
        np.testing.assert_allclose(sole.size[:2], [TUMBLER, SHOE_WIDTH / 2])
        np.testing.assert_allclose(sole.pos, [0, sign * GAUGE / 2, sole.size[2]])


def _check_balance(m, d):
    left, right = reactions(m, d)
    assert min(left, right) > 0
    assert left + right == pytest.approx(WEIGHT, abs=FORCE_TOL)
    assert np.all(d.contact.geom[:, 0] == m.geom("ground").id)
    assert np.all(d.contact.dim == 3) and m.opt.cone == mj.mjtCone.mjCONE_ELLIPTIC
    local = d.efc_force[d.contact.efc_address[:, None] + np.arange(3)]
    forces = np.einsum("ni,nij->nj", local, d.contact.frame.reshape(-1, 3, 3))
    x, y, z = d.contact.pos.T
    fx, fy, fz = forces.T
    cx, cy, _ = d.subtree_com[0]
    centres = np.where(d.contact.geom[:, 1] == m.geom("left_sole").id, GAUGE / 2, -GAUGE / 2)
    offset_moment = (y - centres) @ fz - z @ fy
    expected_left = WEIGHT / 2 + (WEIGHT * cy - offset_moment) / GAUGE
    assert left == pytest.approx(expected_left, abs=FORCE_TOL)
    assert right == pytest.approx(WEIGHT - expected_left, abs=FORCE_TOL)
    assert x @ fz - z @ fx == pytest.approx(WEIGHT * cx, abs=WEIGHT * MM)
    assert np.max(np.abs(d.contact.dist)) < MM
    np.testing.assert_allclose(d.qvel, 0, atol=1e-4)
    np.testing.assert_allclose(d.qpos[[0, 1, 4, 5, 6]], 0, atol=1e-4)


def _device_loads(world):
    """Read the last CUDA solve directly, independently of the viewer's CPU snapshot."""
    import mujoco_warp as mjw
    import warp as wp

    gpu = world._cuda
    n = int(gpu.data.nacon.numpy()[0])
    assert n > 0
    with wp.ScopedDevice(gpu.device):
        ids = wp.array(np.arange(n, dtype=np.int32), dtype=int)
        forces = wp.empty(n, dtype=wp.spatial_vector)
        mjw.contact_force(gpu.model, gpu.data, ids, True, forces)
        vertical = forces.numpy()[:, 2]
        geoms = gpu.data.contact.geom.numpy()[:n]
        y = gpu.data.contact.pos.numpy()[:n, 1]
    sign = np.where(geoms[:, 0] == world.model.geom("ground").id, 1, -1)
    return (vertical * sign)[y > 0].sum(), (vertical * sign)[y < 0].sum()


def _drop(device, side_reach, hz):
    world = World("support", device=device, side_reach=side_reach, timestep=1 / hz)
    m, d = world.model, world.data
    if device != "cpu":
        assert world._cuda.data.qpos.device.is_cuda
    dt = m.opt.timestep
    initial = d.qpos.copy()
    assert d.ncon == 0 and reactions(m, d) == (0, 0)
    trajectory = []
    impact = None
    penetration = 0
    for _ in range(hz // 4):
        world.step()
        trajectory.append(np.r_[d.qpos, d.qvel])
        if impact is None:
            assert d.qvel[2] == pytest.approx(-G * d.time, abs=1e-5)
            height = HEIGHT - G * d.time * (d.time + dt) / 2
            assert d.qpos[2] == pytest.approx(height, abs=1e-6)
            if d.ncon:
                impact = d.time
        if impact is not None:
            penetration = max(penetration, -min(d.contact.dist, default=0))
            assert d.qpos[2] < MM
            assert d.qvel[2] < np.sqrt(2 * G * MM)
    assert impact == pytest.approx(IMPACT, abs=dt)
    tau = m.geom("left_sole").solref[0]
    assert 0 < penetration < G * IMPACT * (dt + tau / np.e)
    for seconds in (1, 5):
        world.step(round((seconds - d.time) * hz))
        assert d.time == seconds
        _check_balance(m, d)
        trajectory.append(np.r_[d.qpos, d.qvel])
    loads = reactions(m, d)
    if device != "cpu":
        np.testing.assert_allclose(_device_loads(world), loads, atol=FORCE_TOL)
    if side_reach:
        assert loads[0] > loads[1] + FORCE_TOL
    world.reset()
    assert d.time == 0 and d.ncon == 0
    np.testing.assert_array_equal(d.qpos, initial)
    np.testing.assert_array_equal(d.qvel, 0)
    world.step()
    np.testing.assert_allclose(np.r_[d.qpos, d.qvel], trajectory[0], atol=1e-7)
    return np.array(trajectory), penetration, loads


@pytest.fixture(scope="module", params=[False, True], ids=["ready", "side-reach"])
def cpu_drops(request):
    return request.param, {hz: _drop("cpu", request.param, hz) for hz in (256, 512)}


def test_drop_and_timestep_refinement(cpu_drops):
    _, drops = cpu_drops
    coarse, depth, loads = drops[256]
    fine, fine_depth, fine_loads = drops[512]
    assert abs(depth - fine_depth) < G * IMPACT / 256
    np.testing.assert_allclose(coarse[-2:], fine[-2:], atol=1e-4)
    np.testing.assert_allclose(loads, fine_loads, atol=FORCE_TOL)


@pytest.mark.skipif(os.environ.get("HMA_TEST_CUDA") != "1", reason="set HMA_TEST_CUDA=1")
def test_cuda_matches_cpu_during_release(cpu_drops):
    side_reach, drops = cpu_drops
    for hz, (cpu, _, _) in drops.items():
        gpu, _, _ = _drop("cuda:0", side_reach, hz)
        np.testing.assert_allclose(gpu, cpu, atol=1e-4)
