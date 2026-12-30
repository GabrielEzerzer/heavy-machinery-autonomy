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


def _bed_under(model, data, sites, dx, device):
    """Return flat soil beds, each with the machine standing where the data has it."""
    from hma.world.terrain import Terrain

    terrain = Terrain(model, sites, dx, device)
    bodies = [model.body("base").id, terrain.bucket, *terrain.guards]
    pose = np.concatenate([data.xpos[bodies], data.xquat[bodies][:, [1, 2, 3, 0]]], axis=1)
    terrain.pose.assign(np.repeat(pose[None].astype(np.float32), sites, axis=0))
    return terrain


@pytest.mark.parametrize("site", [0, 1])
def test_soil_under_the_chassis_stops_only_its_own_site(device, site):
    pytest.importorskip("warp")
    from hma.world.articulation import articulated_model

    model = articulated_model(tracks=True, soil_dx=0.1)
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, 0)
    mj.mj_kinematics(model, data)
    terrain = _bed_under(model, data, 2, 0.1, device)
    bed = np.zeros(terrain.height.shape, np.float32)
    column = tuple(
        np.floor((data.xpos[model.body("base").id][:2] + [0.35, 0.25] + 10) / 0.1).astype(int)
    )
    bed[(slice(None), *column)] = 0.40
    bed[(site, *column)] = 0.44
    terrain.height.assign(bed)
    with pytest.raises(MachineFault, match=rf"worlds \[{site}\]"):
        terrain._check_pose()
        terrain.check()
    np.testing.assert_array_equal(terrain.invalid.numpy(), np.arange(2) == site)


@pytest.mark.parametrize("dx", [0.1, 0.05, 0.025])
@pytest.mark.parametrize(
    "x, y, yaw, tilt, roll",
    [(0, 0.007, 0, 0, 0), (0, -0.007, 0, 0, 0), (0.013, -0.021, 0.6, 0.15, -0.1)],
)
def test_no_column_between_the_tracks_runs_into_the_chassis(device, dx, x, y, yaw, tilt, roll):
    """Take the columns from rays against the visible chassis and from the plate, not the guard."""
    pytest.importorskip("warp")
    from hma.world.articulation import articulated_model

    model = articulated_model(tracks=True, soil_dx=dx)
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, 0)
    data.qpos[:3] = x, y, 0
    data.qpos[3:7] = 1, 0, 0, 0
    for axis, angle in zip(np.eye(3)[[2, 1, 0]], (yaw, tilt, roll), strict=True):
        turn, before = np.zeros(4), data.qpos[3:7].copy()
        mj.mju_axisAngle2Quat(turn, axis, angle)
        mj.mju_mulQuat(data.qpos[3:7], before, turn)
    mj.mj_kinematics(model, data)
    base, chassis = model.body("base").id, model.geom("chassis").id
    origin, axes = data.xpos[base], data.xmat[base].reshape(3, 3)
    n = round(20 / dx)
    centres = (np.arange(n) - (n - 1) / 2) * dx
    nine = {
        tuple(np.floor((origin + axes @ [a, b, 0.42])[:2] / dx + n / 2).astype(int))
        for a in (-0.75, 0, 0.75)
        for b in (-0.55, 0, 0.55)
    }

    def over(i, j, z):
        """Return the world height and machine position where a column's centre reaches level z."""
        point = np.array([centres[i], centres[j], 0]) - origin
        point[2] = (z - axes[:2, 2] @ point[:2]) / axes[2, 2]
        return point[2] + origin[2], axes.T @ point

    under, hit, outside = [], [], []
    near = np.flatnonzero(np.abs(centres) < 1.6)
    for i, j in np.stack(np.meshgrid(near, near), axis=-1).reshape(-1, 2):
        plate, (ahead, side, _) = over(i, j, 0.42)
        beyond = max(abs(ahead) - 0.75, abs(side) - 0.745)
        if beyond < -1e-4:
            under.append((i, j, plate))
        elif 1e-4 < beyond < 0.3:
            outside.append((i, j, plate))
        top, _ = over(i, j, 0.5)
        foot = np.array([centres[i], centres[j], -1.0])
        rise = mj.mj_rayMesh(model, data, chassis, foot, np.array([0.0, 0.0, 1.0]), None)
        if beyond < -1e-4 and 0 <= rise < top + 1:
            hit.append((i, j, top))
    assert len(under) == pytest.approx(1.5 * 1.49 / dx**2, rel=0.12)

    def metal(a, b):
        """Return the height above the tracks of the metal over a machine position, or None."""
        foot = origin + axes @ [a, b, -1.0]
        rise = mj.mj_rayMesh(model, data, chassis, foot, axes[:, 2], None)
        return rise - 1 if rise >= 0 else None

    known = {(a, 0): 0.44 for a in (-0.45, 0.45)} | {(0, b): 0.44 for b in (-0.4, 0.4)}
    known |= {(a, b): 0.395 for a in (-0.45, 0.45) for b in (-0.65, 0.65)}
    for place, low in known.items():
        assert metal(*place) == pytest.approx(low, abs=0.01)
    assert all(
        metal(*place) is None for place in [(0, 0), (0, -0.74), (0, 0.74), (0, 0.85), (1, 0)]
    )

    terrain = _bed_under(model, data, 1, dx, device)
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

    def some(cells, count=60):
        """The columns nearest each edge of the plate, and others at random."""
        ends = [
            f(cells, key=lambda c: over(*c[:2], 0.42)[1][k]) for f in (min, max) for k in (0, 1)
        ]
        order = np.random.default_rng(0).permutation(len(cells))[:count]
        return ends + [cells[k] for k in order]

    def column(a, b, up):
        """Return the column holding a machine position, and the world height of that position."""
        point = origin + axes @ [a, b, up]
        return *np.floor(point[:2] / dx + n / 2).astype(int), point[2]

    assert all([stops(*column(a, b, 0.5)) for a, b in known])
    if dx == 0.1 and not yaw:
        assert stops(*column(0, np.copysign(0.743, y), 0.5))
    assert not any(
        stops(*column(a, b, 0.5)) for a, b in [(0, -0.9), (0, 0.9), (-0.95, 0), (0.95, 0)]
    )
    assert all(stops(*cell) for cell in some(hit))
    for i, j, plate in some(under):
        assert stops(i, j, plate + 1e-3)
        assert (i, j) in nine or not stops(i, j, plate - 1e-3)
    assert not any(stops(i, j, z + 0.05) for i, j, z in some(outside) if (i, j) not in nine)
    for a in (-0.75, 0, 0.75):
        for b in (-0.55, 0, 0.55):
            point = origin + axes @ [a, b, 0.42]
            i, j = np.floor(point[:2] / dx + n / 2).astype(int)
            assert stops(i, j, point[2] + 1e-3)
