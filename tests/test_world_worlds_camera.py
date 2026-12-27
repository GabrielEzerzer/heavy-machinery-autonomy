"""Cameras of many worlds. Stand-in views run the real scene and noise but never draw."""

import hashlib
import os

import numpy as np
import pytest

pytest.importorskip("warp")

from hma.world import camera
from hma.world.clearance import CLEARANCE_BIT
from hma.world.material import SAND
from hma.world.scenario import Scenario
from hma.world.trials import Trials, read_inputs
from hma.world.viewer import _scene
from hma.world.worlds import Worlds
from test_world_worlds import JOBS, _targets, build  # noqa: F401

FIELDS = "type", "pos", "mat", "size", "rgba", "matid", "texid", "castshadow", "category"


class StandInView:
    """Turn everything OpenGL would draw into pixels, so any difference changes the whole image."""

    opened = []

    def __init__(self, world):
        self.world, self.scene, self.draws = world, _scene(world), 0
        self.opened.append(self)

    def _pixels(self):
        self.draws += 1
        camera._update_scene(self.world, self.scene)
        seen = hashlib.sha256(self.world.model.hfield_data.tobytes())
        seen.update(self.world.model.hfield_size.tobytes())
        for eye in self.scene.camera:
            seen.update(np.concatenate([eye.pos, eye.forward, eye.up]).tobytes())
        for geom in self.scene.geoms[: self.scene.ngeom]:
            for name in FIELDS:
                seen.update(np.asarray(getattr(geom, name)).tobytes())
        return np.random.default_rng(list(seen.digest()))

    def frame(self):
        return self._pixels().integers(0, 256, (180, 320, 3), np.uint8)

    def range(self):
        return self._pixels().uniform(1, 7, (180, 320))

    def close(self):
        self.opened.remove(self)


@pytest.fixture
def film(build, monkeypatch):  # noqa: F811
    """Worlds whose bed, load and falling soil follow their own swing angle."""
    monkeypatch.setattr(camera, "_CabView", StandInView)
    monkeypatch.setattr(camera, "_DepthView", StandInView)
    monkeypatch.setattr(StandInView, "opened", [])

    def start(count, **view):
        env = build(count, camera=True, depth=True, **view)
        batch, tool = env._batch, env.terrain.tool
        launch, env.spoiled = batch.launch, []

        def dig(commands, soil=()):
            launch(commands, soil=soil)
            turn = np.abs(batch.d.qpos.numpy()[:, 7])
            load = np.stack([101 * turn, 100 * turn, 0 * turn, turn], 1)
            taken = (load - tool.inventory.numpy())[:, 0] / (SAND.density * 0.1**2 * 100)
            env.terrain.height.numpy()[:, 120:130, 100:110] -= taken[:, None, None]
            env.terrain.height.numpy()[env.spoiled, 0, 0] = np.nan
            tool.inventory.numpy()[:] = load
            tool.particles.numpy()[:, 0] = np.stack([turn + 4, turn, turn + 1, turn], 1)
            tool.airborne.numpy()[:] = tool.particles.numpy()[:, 0, 3]

        batch.launch = dig
        return env

    return start


def _same(seen, expected):
    assert len(seen) == len(expected)
    for a, b in zip(seen, expected, strict=True):
        assert a.keys() == b.keys()
        for name in a:
            np.testing.assert_array_equal(a[name], b[name])


@pytest.mark.parametrize("colour", [True, False])
def test_a_world_sees_the_same_alone_and_beside_faults_and_restarts(film, colour, tmp_path):
    env = film(1, colour=colour)
    alone = [env.reset({0: JOBS[1]})[0]]
    alone += [env.step(_targets(3, t)[[1]])[0][0] for t in range(14)]
    row = env.finish(0)
    env.close()
    images = [p["depth_mm"].tobytes() for p in alone]
    assert len(set(images)) >= 6 and ("rgb" in alone[0]) == colour
    assert [round(p["camera_time_s"] * 32) for p in alone[:7]] == [0, 0, 0, 0, 2, 2, 4]

    env = film(3, colour=colour)
    env.reset({0: JOBS[0], 2: JOBS[2]})
    env.step(_targets(3, 0))
    seen = [env.reset({1: JOBS[1]})[1]]
    for t in range(14):
        rows = _targets(3, t)
        if t == 3:
            env._batch.d.overflow.numpy()[0] = CLEARANCE_BIT
        if t in (5, 6):
            env.reset({0: JOBS[2]})
        if t == 7:
            env.finish(2)
        if t == 9:
            env.reset({2: JOBS[1]})
        packets, faults = env.step(rows)
        assert list(faults) == ([0] if t == 3 else [])
        seen.append(packets[1])
    _same(seen, alone)
    assert env.finish(1) == row
    assert len(StandInView.opened) == 1 + colour
    env.save_inputs(1, tmp_path / "world.npz")
    config = read_inputs(tmp_path / "world.npz")[0]
    assert config["camera"] and config["depth"] and config.get("colour", True) == colour
    env.close()
    assert not StandInView.opened


def test_images_show_the_soil_from_before_a_decision_sent_early(film):
    env = film(2, colour=False)
    jobs = {0: JOBS[0], 1: JOBS[1]}
    env.reset(jobs)
    expected = [env.step(_targets(2, t))[0] for t in range(8)]
    env.reset(jobs)
    env.send(_targets(2, 0))
    for t in range(8):
        assert not env.receive()
        if t < 7:
            env.send(_targets(2, t + 1))
        packets = env.packets()
        for i in jobs:
            _same([packets[i]], [expected[t][i]])


def test_worlds_on_one_site_differ_only_by_their_own_noise(film):
    env = film(3, colour=False)
    jobs = [Scenario(7, sensor_seed=s) for s in (1, 2, 1)]
    packets = env.reset(dict(enumerate(jobs)))
    a, b, c = (packets[i] for i in range(3))
    _same([a], [c])
    assert not np.array_equal(a["depth_mm"], b["depth_mm"])
    assert not np.array_equal(a["camera_pose"], b["camera_pose"])
    assert not np.shares_memory(a["depth_mm"], c["depth_mm"])


def test_bad_soil_ends_one_attempt_and_a_drawing_error_ends_all(film, monkeypatch):
    env = film(2, colour=False)
    env.reset({0: JOBS[0], 1: JOBS[1]})
    env.step(_targets(2, 0))
    env.spoiled = [1]
    packets, faults = env.step(_targets(2, 1))
    assert list(packets) == [0] and list(faults) == [1] and "finite heights" in faults[1]
    env.spoiled = []
    env.reset({1: JOBS[1]})
    with monkeypatch.context() as patch:
        patch.setattr(StandInView, "range", lambda self: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            for t in range(2, 4):
                env.step(_targets(2, t))
    assert not env.active.any() and not StandInView.opened
    env.reset({0: JOBS[0]})
    assert sorted(env.step(_targets(2, 0))[0]) == [0] and len(StandInView.opened) == 1


@pytest.mark.parametrize("view", [dict(depth=True), dict(camera=True, colour=False)])
def test_a_camera_needs_something_to_deliver(view):
    with pytest.raises(ValueError, match="Depth requires|Expected colour"):
        Worlds(2, **view)


@pytest.mark.skipif(os.getenv("HMA_TEST_CUDA") != "1", reason="set HMA_TEST_CUDA=1 for OpenGL")
@pytest.mark.parametrize("colour", [True, False])
def test_cuda_worlds_draw_the_images_of_single_trials(colour):
    jobs = [Scenario(s, sensor_seed=s) for s in (7, 19, 83)]
    plans = [np.concatenate([(r := job.commands())[:235:6], r[235:345:2]]) for job in jobs]
    last = len(plans[0])
    view = dict(dx=0.1, camera=True, depth=True, colour=colour)
    alone = []
    for job, plan in zip(jobs, plans, strict=True):
        env = Trials(device="cuda:0", **view)
        alone.append([env.reset([job])[0], *(env.step(row[None])[0] for row in plan)])
        env.close()
    env = Worlds(3, **view)
    seen = [[], [], []]
    env.reset({0: jobs[0], 2: jobs[2]})
    env.step(np.stack([plan[0] for plan in plans]))
    for i, packet in env.reset(dict(enumerate(jobs))).items():
        seen[i].append(packet)
    for step in range(83 + last):
        if step == 69:
            assert env.terrain.tool.airborne.numpy()[2] > 0
            seen[2] = [env.reset({2: jobs[2]})[2]]
        if step == 80:
            assert env.terrain.tool.inventory.numpy()[1, 1] > 1
            env._batch.d.qpos[1:2].assign(np.full((1, 21), np.nan, np.float32))
        rows = np.stack([plans[i][min(env.tick[i], last - 1)] for i in range(3)])
        packets, faults = env.step(rows)
        assert list(faults) == ([1] if step == 80 else [])
        for i, packet in packets.items():
            seen[i].append(packet)
        if step == 82:
            seen[1] = [env.reset({1: jobs[1]})[1]]
        for i in np.flatnonzero(env.active & (env.tick == last)).tolist():
            _same(seen[i], alone[i])
            env.finish(i)
            seen[i] = None
    env.close()
    assert seen == [None] * 3
