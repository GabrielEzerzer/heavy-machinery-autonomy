"""Clearance follows the simulated pose through hydraulic motion and batched substeps."""


import mujoco as mj
import numpy as np
import pytest

from hma.world.clearance import CLEARANCE_BIT, Clearance
from hma.world.cycle import Cycle
from hma.world.dig import Dig, schedule
from hma.world.excavator import POSES
from hma.world.faults import MachineFault
from hma.world.hydraulic import demands
from hma.world.transmission import lever, targets


@pytest.mark.parametrize(
    "angles,deadline,valves",
    [((45, -13, 152, 25), 3.035, False), ((45, -18, 151, 16), 3.0, True)],
)
def test_left_idler_interference_during_motion(angles, deadline, valves):
    world = Cycle(device="cpu", hydraulic=True)
    target = np.radians(angles)
    with pytest.raises(MachineFault, match="clearance"):
        for _ in range(round(deadline * world.hz)):
            if valves:
                effort = demands(world.model, world.data, target, 0, 0)
                command = targets(lever(world.data.qpos), effort)
                world.drive(None, None, None, valves=command)
            else:
                world.drive(target, 0, 0)
    assert 0 < world.data.time <= deadline
    world.reset()
    world.step()


def test_clearance_in_machine_frame_with_contacts_disabled():
    from hma.world.articulation import articulated_model

    model = articulated_model(tracks=True, soil_dx=0.1)
    data = mj.MjData(model)
    guard = Clearance(model)
    data.qpos[:7] = [3, -1, 0.3, 0.8, 0.4, -0.2, 0.4]
    for angles in [(45, 44, 30, -33), (0, -70, 152, 54), (-32, 9, 160, 45)]:
        data.qpos[7:11] = np.radians(angles)
        mj.mj_fwdPosition(model, data)
        with pytest.raises(MachineFault, match="clearance"):
            guard.check(data)
    for rows in (np.radians(list(POSES.values())), schedule()[0], schedule(legacy=True)[0]):
        for row in rows:
            data.qpos[7:11] = row[:4]
            mj.mj_fwdPosition(model, data)
            guard.check(data)


def test_cpu_dig_rejects_house_contact_before_advancing_soil():
    pytest.importorskip("warp")
    world = Dig(device="cpu")
    world.data.qpos[7:11] = np.radians([0, -70, 152, 54])
    with pytest.raises(MachineFault, match="clearance"):
        world.step()
    assert world.data.time == 0


@pytest.mark.cuda
def test_batch_latches_contact_in_one_world_even_after_retraction():
    from hma.world.batch import Batch

    world = Cycle(device="cpu", hydraulic=True)
    batch = Batch(world.model, 2)
    commands = np.zeros((8 * world.hz, 2, 6))
    commands[:, :, :4] = np.radians(POSES["Ready"])
    commands[: 3 * world.hz, 1, :4] = np.radians([45, -18, 151, 16])
    with pytest.raises(MachineFault, match="clearance"):
        batch.run(commands)
    np.testing.assert_array_equal(batch.d.overflow.numpy(), [0, CLEARANCE_BIT])
    world.data.qpos[:] = batch.snapshot()[0][1]
    mj.mj_fwdPosition(world.model, world.data)
    Clearance(world.model).check(world.data)
    batch.reset(np.array([False, True]))
    batch.run(np.zeros((1, 2, 6, 2)), valves=True)
    q = batch.d.qpos.numpy()
    q[0, 7:11] = np.radians([0, -70, 152, 54])
    batch.d.qpos.assign(q)
    with pytest.raises(MachineFault, match="clearance"):
        batch.run(np.zeros((1, 2, 6, 2)), valves=True)
    np.testing.assert_array_equal(batch.d.overflow.numpy(), [CLEARANCE_BIT, 0])


@pytest.mark.parametrize("dx", [0.1, 0.05, 0.025])
@pytest.mark.parametrize("yaw, tilt", [(0.0, 0.0), (0.6, 0.15)])
def test_a_column_into_the_chassis_stops_the_run_wherever_it_stands(device, dx, yaw, tilt):
    """Rays against the visible chassis, not the guard, say which columns run into it."""
    pytest.importorskip("warp")
    from hma.world.articulation import articulated_model
    from hma.world.terrain import Terrain

    model = articulated_model(tracks=True, soil_dx=dx)
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, 0)
    turn, lean = np.zeros((2, 4))
    mj.mju_axisAngle2Quat(turn, np.array([0.0, 0.0, 1.0]), yaw)
    mj.mju_axisAngle2Quat(lean, np.array([0.0, 1.0, 0.0]), tilt)
    data.qpos[:3] = 0.013, -0.021, 0
    mj.mju_mulQuat(data.qpos[3:7], turn, lean)
    mj.mj_kinematics(model, data)
    base, chassis = model.body("base").id, model.geom("chassis").id
    origin, axes = data.xpos[base], data.xmat[base].reshape(3, 3)
    n, up = round(20 / dx), np.array([0.0, 0.0, 1.0])
    centres = (np.arange(n) - (n - 1) / 2) * dx
    near = np.flatnonzero(np.abs(centres) < 1.8)
    under, beside = [], []
    for i, j in np.stack(np.meshgrid(near, near), axis=-1).reshape(-1, 2):
        foot = np.array([centres[i], centres[j], -1.0])
        low, high = (foot[2] + (z - axes[:, 2] @ (foot - origin)) / axes[2, 2] for z in (0.35, 0.5))
        x, y, _ = axes.T @ ([foot[0], foot[1], high] - origin)
        rise = mj.mj_rayMesh(model, data, chassis, foot, up, None)
        if abs(y) < 0.7 and abs(x) < 0.74 and 0 <= rise < high - foot[2]:
            under.append((i, j, low, high))
        elif abs(y) < 0.7 and abs(x) > 0.93 + dx and rise < 0:
            beside.append((i, j, high))
    assert len(under) > 1.5 / dx**2 and len(beside) > 0.5 / dx**2

    terrain = Terrain(model, 1, dx, device)
    pose = np.zeros((1, 5, 7), np.float32)
    for k, body in enumerate((base, terrain.bucket, *terrain.guards)):
        pose[0, k] = [*data.xpos[body], *data.xquat[body, [1, 2, 3, 0]]]
    terrain.pose.assign(pose)
    bed = np.full((1, n, n), -1.0, np.float32)

    def stops(i, j, height):
        bed[0, i, j] = height
        terrain.height.assign(bed)
        bed[0, i, j] = -1.0
        terrain.invalid.zero_()
        try:
            terrain._check_pose()
        except MachineFault:
            return True
        return bool(terrain.invalid.numpy()[0])

    pick = np.random.default_rng(0).permutation
    for k in pick(len(under))[:60]:
        i, j, low, high = under[k]
        assert stops(i, j, high) and not stops(i, j, low)
    assert not any(stops(*beside[k]) for k in pick(len(beside))[:20])
