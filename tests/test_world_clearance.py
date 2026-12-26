"""Clearance follows the simulated pose through hydraulic motion and batched substeps."""

import os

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


@pytest.mark.skipif(os.getenv("HMA_TEST_CUDA") != "1", reason="set HMA_TEST_CUDA=1")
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
