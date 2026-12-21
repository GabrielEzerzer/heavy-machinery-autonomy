"""Cross-check force and motion transforms and the excavation recording on a tracked base."""

import os

import mujoco as mj
import numpy as np
import pytest

from hma.world.articulation import articulated_model
from hma.world.dig import FPS, Dig, schedule
from hma.world.surface import heights

CUDA = pytest.mark.skipif(os.getenv("HMA_TEST_CUDA") != "1", reason="set HMA_TEST_CUDA=1")


def test_no_hidden_floor_or_retained_mass():
    model = articulated_model(tracks=True, soil_dx=0.1)
    assert model.npair == 0
    assert not model.geom_contype.any() and not model.geom_conaffinity.any()
    assert model.body_mass.sum() == pytest.approx(12000)
    with pytest.raises(ValueError):
        articulated_model(250, tracks=True, soil_dx=0.1)
    with pytest.raises(ValueError):
        articulated_model(soil_dx=0.1)


def test_wrench_and_twist_against_native_free_base():
    wp = pytest.importorskip("warp")
    from hma.world.terrain import _motion, _project

    m = articulated_model(tracks=True, soil_dx=0.1)
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, 0)
    d.qpos[3:7] = [0.8, 0.4, -0.2, 0.4]
    d.qpos[7] = 0.51
    d.qvel[:] = np.linspace(-1, 0.9, m.nv)
    mj.mj_forward(m, d)
    base, bucket = m.body("base").id, m.body("bucket").id
    torque, force = np.array([3.0, 40.0, -7.0]), np.array([-110.0, 61.0, -230.0])
    mj.mj_applyFT(m, d, force, torque, d.xpos[bucket], bucket, d.qfrc_applied)
    with wp.ScopedDevice("cpu"):
        x = wp.array(d.xpos[None], dtype=wp.vec3)
        com = wp.array(d.subtree_com[None], dtype=wp.vec3)
        q = wp.array(d.xquat[None], dtype=wp.quat)
        v = wp.array(d.cvel[None], dtype=wp.spatial_vector)
        twist = wp.zeros((1, 2), dtype=wp.spatial_vector)
        pose = wp.empty((1, 2), dtype=wp.transform)
        wp.launch(_motion, (1, 2), [base, bucket, x, q, com, v, pose, twist])
        ft = wp.zeros_like(twist)
        ft.numpy()[0, 1] = np.r_[torque, force]
        axes = wp.array(d.cdof[None], dtype=wp.spatial_vector)
        applied = wp.zeros((1, m.nv), dtype=float)
        wp.launch(_project, (1, 10), [base, bucket, x, com, ft, axes, applied])
        np.testing.assert_allclose(applied.numpy()[0], d.qfrc_applied, atol=2e-4)
        for k, body in enumerate((base, bucket)):
            expected = np.empty(6)
            mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_XBODY, body, expected, 0)
            np.testing.assert_allclose(twist.numpy()[0, k], expected, atol=2e-6)
            np.testing.assert_allclose(
                pose.numpy()[0, k, 3:], d.xquat[body, [1, 2, 3, 0]], atol=1e-6
            )
        assert np.dot(applied.numpy()[0], d.qvel) == pytest.approx(
            ft.numpy()[0, 1] @ twist.numpy()[0, 1], abs=3e-4
        )


def test_material_and_refinement_inputs():
    from dataclasses import replace

    from hma.world.material import SAND, SOILS

    with pytest.raises(ValueError, match="material"):
        Dig(device="cpu", material="unknown")
    for kwargs in ({"density": 0}, {"angle": 90}, {"cohesion": -1}, {"adhesion": np.nan}):
        with pytest.raises(ValueError):
            replace(SAND, **kwargs)
    pytest.importorskip("warp")
    w = Dig(device="cpu", material="dense-sand", dx=0.025, hz=1024)
    assert w.soil == SOILS["dense-sand"]
    assert w.height.shape == (800, 800)
    assert w.model.opt.timestep == 1 / 1024


def test_cpu_settles_repeats_and_rejects_bad_samples():
    pytest.importorskip("warp")
    with pytest.raises(ValueError):
        Dig(device="cpu", hz=256.0)
    w = Dig(device="cpu")
    w.step(FPS)
    assert w.loads.sum() == pytest.approx(12000 * 9.81, rel=0.01)
    q, ground = w.data.qpos.copy(), w.height.copy()
    assert ground.min() < -0.01
    totals = w.earthwork()
    assert totals["compaction_m3"] > 0
    assert totals["cut_kg"] == 0
    assert totals["net_loss_in_cut_cells_kg"] == pytest.approx(totals["other_fill_kg"], abs=1e-4)
    assert totals["delivered_kg"] == 0
    w.reset()
    assert not w.height.any()
    w.step(FPS)
    np.testing.assert_array_equal(w.data.qpos, q)
    np.testing.assert_array_equal(w.height, ground)
    w.circuit.sample["rail"] = np.nan
    with pytest.raises(RuntimeError, match="Invalid excavation"):
        w._sample()


def test_unsupported_terrain_states_and_mismatches():
    pytest.importorskip("warp")
    from hma.world.terrain import Terrain

    w = Dig(device="cpu", dx=0.1)
    with pytest.raises(ValueError, match="cell size"):
        Terrain(w.model, 1, 0.05, "cpu")
    with pytest.raises(ValueError, match="one matching"):
        Terrain(w.model, 2, 0.1, "cpu").apply_cpu(w.model, w.data)
    for pos in ([0, 9, 0], [0, 0, -2.01], [0, 0, -0.5]):
        w.reset()
        w.data.qpos[:3] = pos
        with pytest.raises(RuntimeError, match="soil bed"):
            w.step()
    w.reset()
    w.data.qpos[3:7] = [0, 1, 0, 0]
    with pytest.raises(RuntimeError, match="overturned"):
        w.step()


def _entry(w, number):
    w.step(w._stages.index(f"Enter {number}") - w.index)
    mesh = w.model.mesh(w.model.geom("bucket_runner_2").dataid[0])
    start = mesh.vertadr[0]
    vertices = w.model.mesh_vert[start : start + mesh.vertnum[0]]
    tip = w.data.site("bucket_tip").xpos
    before = w.inventory[0]
    entry = False
    while w.index < w._stages.index(f"Lift {number}"):
        old = tip.copy()
        w.step()
        runner = w.data.geom("bucket_runner_2")
        points = vertices @ runner.xmat.reshape(3, 3).T + runner.xpos
        i, j = np.floor(points[:, :2] / w._dx + len(w.height) / 2).astype(int).T
        assert (w.height[i, j] - points[:, 2]).max() < 0.05
        axis = w.data.body("bucket").xmat.reshape(3, 3) @ [0.134, 0, 0.124]
        travel = tip - old
        if not entry and w.inventory[0] > before:
            assert axis @ travel > np.cos(np.radians(35)) * np.linalg.norm(axis) * np.linalg.norm(
                travel
            )
            entry = True
        if w.stage == f"Cut {number}":
            assert axis @ travel > 0
    assert entry


@CUDA
def test_persistent_cuts_replay_and_reset(tmp_path):
    from hma.world.viewer import _Dig

    path = tmp_path / "dig.npz"
    live = Dig()
    live.record(path)
    w = Dig(replay=path)
    assert w._dx == 0.025 and w.hz == 256
    mass_per_metre = w.soil.density * w._dx**2
    pile_start = round(12 / w._dx)
    view = _Dig(w)
    view.playing = True
    view.advance(0)
    view.advance(1 / FPS)
    assert w.index == 1
    assert w.data.time == 1 / FPS
    w.step(FPS - 1)
    assert w.loads.sum() == pytest.approx(12000 * 9.81, rel=0.01)
    assert np.min(w.height) < -0.01
    previous = 0.0
    floor = 0.0
    for i in (1, 2):
        _entry(w, i)
        assert w.height.min() < floor
        floor = w.height.min()
        w.step(w._stages.index(f"Swing {i}") + 1 - w.index)
        held = w.inventory[1]
        assert held > 100
        while w.stage == f"Swing {i}":
            assert w.inventory[1] == pytest.approx(held)
            w.step()
        peak = 0.0
        while w.index < w._stages.index(f"Retract {i}"):
            w.step()
            peak = max(peak, w.airborne)
            if w.airborne > held / 2:
                totals = w.earthwork()
                assert totals["delivered_kg"] < previous + held / 2 + 0.1
                assert abs(totals["mass_error_kg"]) < 0.1
        assert peak > 0 and w.airborne == 0
        cut, load, spill, dumped = w.inventory
        assert load == 0
        assert dumped == pytest.approx(previous + held)
        pile = w.height[:, pile_start:].sum(dtype=float) * mass_per_metre
        assert dumped == pytest.approx(pile, abs=0.1)
        assert w.earthwork()["delivered_kg"] == pytest.approx(pile, abs=0.1)
        assert cut == pytest.approx(dumped + spill)
        np.testing.assert_allclose(heights(w.model), w.height, atol=3e-7)
        previous = dumped
    w.step(len(w.commands))
    assert w.finished and w.data.qpos[0] > 7.5
    np.testing.assert_array_equal(w.data.qpos, live.data.qpos)
    np.testing.assert_array_equal(w.height, live.height)
    np.testing.assert_array_equal(w.compaction, live.compaction)
    assert w.earthwork() == live.earthwork()
    assert abs((w.height.astype(float) + w.compaction).sum() * mass_per_metre) < 0.1
    for sim in (w, live):
        sim.reset()
        assert not sim.inventory.any() and not sim.compaction.any()
        assert not sim.height.any() and not heights(sim.model).any()
    with np.load(path) as a:
        bad = dict(a)
    assert bad["material"].item() == "sand"
    with pytest.raises(ValueError, match="material"):
        Dig(replay=path, material="sand")
    np.savez(path, **(bad | {"material": "clay"}))
    with pytest.raises(ValueError, match="terrain disagrees"):
        Dig(replay=path)
    w._values.fill(0)
    with pytest.raises(ValueError, match="terrain disagrees"):
        w._validate()
    w._values = bad["values"]
    w._packets[0, 3] = -1
    with pytest.raises(ValueError):
        w._validate()
    w._packets = bad["particles"]
    w._frames[10, -8] = -50000
    with pytest.raises(ValueError):
        w._validate()
    bad["cells"][-1] = -1
    np.savez(path, **bad)
    with pytest.raises(ValueError):
        Dig(replay=path)


@CUDA
def test_port_response_and_soil_isolation():
    from hma.world.batch import Batch
    from hma.world.terrain import Terrain

    m = articulated_model(tracks=True, soil_dx=0.1)
    terrain = Terrain(m, 3, 0.1, "cuda:0")
    for count in (1, 4):
        with pytest.raises(ValueError, match="world count"):
            Batch(m, count, terrain=terrain)
    m.opt.timestep /= 2
    with pytest.raises(ValueError, match="timestep"):
        Batch(m, 3, terrain=terrain)
    m.opt.timestep *= 2
    batch = Batch(m, 3, terrain=terrain)
    commands, stages = schedule()
    middle = stages.index("Cut 1") + FPS
    end = stages.index("Swing 1")
    block = np.repeat(commands[:end, None, :], 3, axis=1)
    block[:, 1, 0] = 0.0
    block = block.repeat(8, axis=0)

    def prepare():
        ground = terrain.height.numpy()
        ground[0, 125:, :] = -1.5
        terrain.height.assign(ground)

    def survivor():
        fields = (
            *batch.snapshot(),
            terrain.height,
            terrain.compaction,
            terrain.tool.inventory,
            terrain.tool.airborne,
            terrain.tool._flight.required_work,
            terrain.tool._advance,
            terrain.tool.particles,
            terrain.shell.stored,
            terrain.tracks.history,
            terrain.tracks.loads,
            terrain.wrench,
        )
        return [(a if isinstance(a, np.ndarray) else a.numpy())[2].copy() for a in fields]

    prepare()
    batch.run(block)
    reference = survivor()
    q, _, _, oil = batch.snapshot()
    inventory = terrain.tool.inventory.numpy()
    assert inventory[0, 0] == 0 and inventory[2, 1] > 100
    assert abs(oil["pressure"][0, 1, 0] - oil["pressure"][2, 1, 0]) > 1e6
    assert np.linalg.norm(q[0, 7:11] - q[2, 7:11]) > 1e-6
    batch.reset()
    prepare()
    batch.run(block[: middle * 8])
    assert np.all(terrain.tool.inventory.numpy()[1:, 1] > 0)
    before = terrain.height.numpy()
    batch.reset(np.array([False, True, False]))
    after = terrain.height.numpy()
    assert not after[1].any() and not terrain.compaction.numpy()[1].any()
    assert not terrain.tool.inventory.numpy()[1].any()
    assert not terrain.wrench.numpy()[1].any() and not terrain.tracks.loads.numpy()[1].any()
    np.testing.assert_array_equal(before[[0, 2]], after[[0, 2]])
    batch.run(block[middle * 8 :])
    for actual, expected in zip(survivor(), reference, strict=True):
        np.testing.assert_array_equal(actual, expected)
    batch.run(oil["command"][None], valves=True)
    np.testing.assert_array_equal(batch.snapshot()[3]["command"], oil["command"])
    q = batch.d.qpos.numpy()
    q[1, 1] = 9
    batch.d.qpos.assign(q)
    with pytest.raises(RuntimeError, match="soil bed"):
        batch.run(block[:2])
    batch.reset(np.array([True, False, False]))
    with pytest.raises(RuntimeError, match="soil bed"):
        terrain.check()
    batch.reset(np.array([False, True, False]))
    terrain.check()
