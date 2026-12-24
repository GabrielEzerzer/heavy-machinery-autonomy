"""A restarted world digs like a new one, whatever its last attempt left behind."""

import mujoco as mj
import numpy as np
import pytest

pytest.importorskip("warp")

import warp as wp

from hma.world.articulation import articulated_model
from hma.world.scenario import Scenario
from hma.world.terrain import Terrain

JOB = Scenario(7)


def _turn(a, b):
    x, y, z, w = np.moveaxis(a, -1, 0)
    i, j, k, r = np.moveaxis(b * [-1, -1, -1, 1], -1, 0)
    return np.stack([w * i + x * r + y * k - z * j, w * j - x * k + y * r + z * i], -1), (
        w * k + x * j - y * i + z * r
    )


def _motion(model):
    """Cut, lift and tip out a load eight times faster than the script, creeping forward."""
    rows = JOB.commands()
    lifted = rows[400]
    tipped = lifted.copy()
    tipped[3] = 0.6
    pour = np.linspace(lifted, tipped, 12)
    rows = np.concatenate([rows[235:345:2], rows[345:400:3], pour, np.tile(tipped, (110, 1))])
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, 0)
    data.qpos[2] -= 0.01
    bodies = [model.body(name).id for name in ("base", "bucket", "arm", "boom", "upper")]
    pose = np.empty((len(rows), 5, 7))
    for k, row in enumerate(rows):
        data.qpos[7:11] = row[:4]
        mj.mj_kinematics(model, data)
        pose[k, :, :3], pose[k, :, 3:] = data.xpos[bodies], data.xquat[bodies][:, [1, 2, 3, 0]]
    pose[:, :, 0] += 0.0005 * np.arange(len(rows))[:, None]
    velocity = np.zeros((len(rows), 2, 6))
    velocity[1:, :, 3:] = np.diff(pose[:, :2, :3], axis=0) / model.opt.timestep
    level, upright = _turn(pose[1:, :2, 3:], pose[:-1, :2, 3:])
    velocity[1:, :, :2] = 2 * level / model.opt.timestep
    velocity[1:, :, 2] = 2 * upright / model.opt.timestep
    return pose, velocity


def _arrays(owner, count):
    """Every array with one row per world, in the terrain and everything it holds."""
    names = owner._cls.vars if isinstance(owner, wp._src.codegen.StructInstance) else vars(owner)
    for name in names:
        value = getattr(owner, name)
        if isinstance(value, wp.array):
            if value.ndim and value.shape[0] == count and value.ptr:
                yield f"{type(owner).__name__}.{name}", value
        elif isinstance(value, wp._src.codegen.StructInstance) or type(value).__module__.startswith(
            "hma.world"
        ):
            yield from _arrays(value, count)


def _spoil(row):
    if row.dtype.names:
        for name in row.dtype.names:
            _spoil(row[name])
    else:
        row[...] = 1 if row.dtype.kind in "iub" else 7


def _advance(terrain, motion, steps):
    """Move each world by its own step of the motion and return its load and forces."""
    pose, velocity = motion
    terrain.pose.numpy()[:] = pose[steps]
    terrain.velocity.numpy()[:] = velocity[steps]
    speed, applied = (wp.zeros((2, 20), dtype=float, device="cpu") for _ in "vf")
    terrain._contact(speed, applied)
    parts = terrain.wrench, terrain.tool.inventory, terrain.tool.airborne, terrain.height, applied
    return [[a.numpy()[w].tobytes() for a in (*parts, terrain.compaction)] for w in range(2)]


def _fresh(model):
    terrain = Terrain(model, 2, 0.1, "cpu")
    terrain.reset()
    terrain.height.assign(np.stack([JOB.bed(0.1)] * 2))
    return terrain


@pytest.fixture(scope="module")
def dig():
    model = articulated_model(tracks=True, soil_dx=0.1)
    model.opt.timestep = 1 / 256
    motion = _motion(model)
    terrain = _fresh(model)
    expected = [_advance(terrain, motion, [k, k]) for k in range(len(motion[0]))]
    cut, _, _, dumped = terrain.tool.inventory.numpy()[0]
    assert cut > 200 and dumped > terrain.tool.airborne.numpy()[0] + 50
    return model, motion, expected


@pytest.mark.parametrize("restart, garbage", [(40, False), (95, False), (40, True)])
def test_reset_leaves_nothing_behind_and_does_not_touch_the_neighbour(dig, restart, garbage):
    model, motion, expected = dig
    terrain, end = _fresh(model), len(expected)
    for k in range(restart):
        _advance(terrain, motion, [k, k])
    assert (terrain.tool.airborne.numpy()[0] > 0) == (restart == 95)
    if garbage:
        spoiled = [name for name, a in _arrays(terrain, 2) if not _spoil(a.numpy()[:1])]
        assert len(spoiled) > 40
    terrain.reset(np.array([True, False]))
    terrain.height.numpy()[0] = JOB.bed(0.1)
    for k in range(end):
        after = min(k + restart, end - 1)
        first, second = _advance(terrain, motion, [k, after])
        assert first == expected[k][0], k
        if after == k + restart:
            assert second == expected[after][1], k
