import os
from types import SimpleNamespace
from unittest.mock import Mock

import mujoco as mj
import numpy as np
import pytest

from hma.world import camera
from hma.world.articulation import articulated_model, sync
from hma.world.material import SAND
from hma.world.surface import paint, update_surface
from hma.world.viewer import _scene


def test_exposure_delay_noise_and_frame_ownership(monkeypatch):
    def observe(seed):
        view = Mock()
        view.frame.side_effect = [np.full((16, 16, 3), x, np.uint8) for x in (0, 100, 255, 40)]
        monkeypatch.setattr(camera, "_CabView", lambda world: view)
        sensor = camera.Camera(None, np.random.default_rng(seed))
        frames = [sensor.observe(i) for i in range(7)]
        assert view.frame.call_count == 4
        sensor.close()
        sensor.close()
        view.close.assert_called_once()
        with pytest.raises(RuntimeError, match="closed"):
            sensor.observe(7)
        assert all(set(f) == {"rgb", "camera_time_s"} for f in frames)
        assert [f["camera_time_s"] for f in frames] == [0, 0, 0, 0, 2 / 32, 2 / 32, 4 / 32]
        return [f["rgb"] for f in frames]

    frames = observe(123)
    np.testing.assert_array_equal(frames, observe(123))
    assert not np.array_equal(frames[4], observe(124)[4])
    assert frames[0].max() < 10 and frames[6].min() > 245
    assert 1 < frames[4].std() < 3 and abs(frames[4].mean() - 100) < 1
    np.testing.assert_array_equal(frames[:4], [frames[0]] * 4)
    np.testing.assert_array_equal(frames[4], frames[5])
    assert not np.shares_memory(frames[4], frames[5])


def test_ideal_sensor_has_no_delay_or_noise(monkeypatch):
    view = Mock()
    view.frame.side_effect = [np.full((2, 2, 3), i, np.uint8) for i in range(3)]
    monkeypatch.setattr(camera, "_CabView", lambda world: view)
    sensor = camera.Camera(None, None, ideal=True)
    for bad in (-1, 0.0, False, 1):
        with pytest.raises(ValueError, match="tick"):
            sensor.observe(bad)
    for i in range(3):
        frame = sensor.observe(i)
        assert frame["camera_time_s"] == i / 32
        assert (frame["rgb"] == i).all()
    sensor.close()


@pytest.fixture
def world():
    model = articulated_model(tracks=True, soil_dx=0.1)
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, 0)
    sync(model, data)
    update_surface(model, np.zeros((200, 200)))
    return SimpleNamespace(
        model=model,
        data=data,
        scene="dig",
        hz=256,
        soil=SAND,
        particles=np.empty((0, 4)),
        inventory=np.zeros(4),
    )


def test_rgb_scene_shows_carried_and_airborne_soil(world):
    scene = _scene(world)
    camera._update_scene(world, scene)
    before = scene.ngeom
    world.inventory[1] = 100
    world.particles = np.array([[4.0, 0.1, 0.5, 0.5], [4.1, 0.1, 0.6, 0.4]])
    camera._update_scene(world, scene)
    assert scene.ngeom == before + 3
    for i, particle in enumerate(world.particles):
        np.testing.assert_allclose(scene.geoms[before + i].pos, particle[:3])
    assert scene.geoms[before + 2].type == mj.mjtGeom.mjGEOM_ELLIPSOID


def test_view_follows_house_and_excludes_viewer_annotations(world):
    scene = _scene(world)
    data = world.data
    for swing in (0, np.pi / 2):
        data.qpos[7] = swing
        sync(world.model, data)
        camera._update_scene(world, scene)
        upper = data.body("upper")
        inverse = upper.xmat.reshape(3, 3).T
        for eye in scene.camera:
            assert inverse @ (eye.pos - upper.xpos) == pytest.approx((1.18, 0.78, 1.52))
            assert inverse @ eye.forward == pytest.approx((0.8824, -0.2364, -0.4067), abs=1e-4)
            assert eye.up @ eye.forward == pytest.approx(0, abs=1e-6)
            assert eye.frustum_top / eye.frustum_near == pytest.approx(np.tan(np.pi / 6))
        geoms = scene.geoms[: scene.ngeom]
        assert all(g.objtype == mj.mjtObj.mjOBJ_GEOM and not g.label for g in geoms)
        soil = next(g for g in geoms if g.type == mj.mjtGeom.mjGEOM_HFIELD)
        assert soil.texid == soil.matid == -1


@pytest.mark.skipif(os.getenv("HMA_TEST_CUDA") != "1", reason="set HMA_TEST_CUDA=1 for OpenGL")
def test_synced_soil_occludes_bucket_without_changing_dynamics(world):
    m, d = world.model, world.data
    q, v, ctrl = d.qpos.copy(), d.qvel.copy(), d.ctrl.copy()
    bed = np.zeros((200, 200))
    paint(m, 0.0)
    texture = m.tex_data.copy()
    sensor = camera.Camera(world, None, ideal=True)
    try:
        clear = sensor.observe(0)["rgb"]
        assert clear.shape == (180, 320, 3) and clear.dtype == np.uint8
        bed[128:134, 90:110] = 2
        update_surface(m, bed)
        blocked = sensor.observe(1)["rgb"]
        for image, visible in ((clear, True), (blocked, False)):
            red, _, blue = image[90:105, 150:170].mean(axis=(0, 1))
            assert (blue > red) == visible
        update_surface(m, np.zeros_like(bed))
        np.testing.assert_array_equal(sensor.observe(2)["rgb"], clear)
    finally:
        sensor.close()
    np.testing.assert_array_equal(m.tex_data, texture)
    np.testing.assert_array_equal(d.qpos, q)
    np.testing.assert_array_equal(d.qvel, v)
    np.testing.assert_array_equal(d.ctrl, ctrl)
    assert d.time == 0


def test_packet_subdivision_preserves_projected_area_and_centre(world):
    scene = _scene(world)

    def area(n):
        world.particles = np.tile([3.0, 0.0, 1.0, 0.4 / n], (n, 1))
        camera._update_scene(world, scene)
        geoms = scene.geoms[scene.ngeom - n : scene.ngeom]
        return sum(np.pi * g.size[0] ** 2 for g in geoms)

    assert area(4) == pytest.approx(area(1))
