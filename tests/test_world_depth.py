import os

import mujoco as mj
import numpy as np
import pytest

from hma.world import camera, depth
from hma.world.depth import DepthSensor, range_noise
from hma.world.scenario import Scenario
from hma.world.surface import update_surface
from test_world_camera import world as machine  # noqa: F401

MATRIX, MOUNT = camera.intrinsics(), camera.mount()


def sensor(seed=0, **settings):
    return DepthSensor(np.random.default_rng(seed), MATRIX, MOUNT, **settings)


def test_ideal_depth_keeps_planar_scale_and_range_limits():
    z = np.full((180, 320), 3.2)
    z[0, 0], z[0, 1] = 0.59, 8.01
    image = sensor(ideal=True).expose(z, 1.5)
    assert image["depth_mm"].dtype == np.uint16 and image["depth_time_s"] == 1.5
    assert image["depth_mm"][0, 0] == image["depth_mm"][0, 1] == 0
    assert (image["depth_mm"][1:] == 3200).all()
    np.testing.assert_array_equal(image["camera_pose"], MOUNT)


def test_reported_pose_carries_the_fixed_mount_error():
    unit, flat = sensor(5), np.full((180, 320), 3.0)
    pose = unit.expose(flat, 0.0)["camera_pose"]
    np.testing.assert_array_equal(pose, unit.expose(flat, 0.0625)["camera_pose"])
    np.testing.assert_allclose(pose[:, :3] @ pose[:, :3].T, np.eye(3), atol=1e-12)
    turn = np.degrees(np.arccos((np.trace(pose[:, :3] @ MOUNT[:, :3].T) - 1) / 2))
    assert 0.02 < turn < 0.7
    assert 0.001 < np.linalg.norm(pose[:, 3] - MOUNT[:, 3]) < 0.025


@pytest.mark.parametrize("z", (2.0, 5.0))
def test_noise_grows_with_range_and_repeats_by_seed(z, monkeypatch):
    monkeypatch.setattr(depth, "SCALE", 0)
    monkeypatch.setattr(depth, "FRAME_LOSS", 0)
    flat = np.full((180, 320), z)
    image = sensor(3).expose(flat, 0.0)["depth_mm"]
    np.testing.assert_array_equal(image, sensor(3).expose(flat, 0.0)["depth_mm"])
    assert not np.array_equal(image, sensor(4).expose(flat, 0.0)["depth_mm"])
    seen = image[image > 0] / 1000
    assert 0.01 < 1 - seen.size / image.size < 0.05
    assert seen.std() == pytest.approx(range_noise(z, MATRIX[0, 0], 320), rel=0.15)
    assert seen.mean() == pytest.approx(z, rel=0.002)


def test_occlusion_edges_have_no_return():
    z = np.full((180, 320), 4.0)
    z[:, 160:] = 2.0
    image = sensor(1).expose(z, 0.0)["depth_mm"]
    assert (image[:, 159:161] == 0).all() and (image[:, 100:159] > 0).mean() > 0.9


def test_lost_frame_repeats_the_old_exposure_with_its_own_time(monkeypatch):
    unit = sensor(2)
    first = unit.expose(np.full((180, 320), 2.0), 0.0)
    monkeypatch.setattr(depth, "FRAME_LOSS", 1)
    second = unit.expose(np.full((180, 320), 4.0), 0.0625)
    assert second["depth_time_s"] == 0
    np.testing.assert_array_equal(second["depth_mm"], first["depth_mm"])


def test_depth_shares_the_delayed_exposure_and_leaves_colour_noise_alone(monkeypatch):
    class View:
        def __init__(self, _):
            self.count = 0

        def frame(self):
            self.count += 1
            return np.full((180, 320, 3), 40 * self.count, np.uint8)

        def range(self):
            self.count += 1
            return np.full((180, 320), float(self.count))

        def close(self):
            pass

    monkeypatch.setattr(camera, "_CabView", View)
    monkeypatch.setattr(camera, "_DepthView", View)
    monkeypatch.setattr(depth, "FRAME_LOSS", 0)
    plain = camera.Camera(None, np.random.default_rng(5))
    both = camera.Camera(None, np.random.default_rng(5), depth_rng=np.random.default_rng(6))
    for tick in range(7):
        colour, packet = plain.observe(tick), both.observe(tick)
        assert set(packet) - set(colour) == {
            "depth_mm",
            "depth_time_s",
            "camera_matrix",
            "camera_pose",
        }
        np.testing.assert_array_equal(colour["rgb"], packet["rgb"])
        assert packet["depth_time_s"] == packet["camera_time_s"] == colour["camera_time_s"]
        exposure = 1 + packet["depth_time_s"] * 16
        assert np.median(packet["depth_mm"]) == pytest.approx(1000 * exposure, rel=0.02)


def test_depth_alone_draws_no_colour_and_delivers_the_same_packets(monkeypatch):
    views = []

    class View:
        def __init__(self, _):
            views.append(self)

        def frame(self):
            return np.zeros((180, 320, 3), np.uint8)

        def range(self):
            return np.full((180, 320), 3.0)

        def close(self):
            views.remove(self)

    monkeypatch.setattr(camera, "_CabView", View)
    monkeypatch.setattr(camera, "_DepthView", View)
    with pytest.raises(ValueError, match="colour, depth"):
        camera.Camera(None, None, colour=False)
    both = camera.Camera(None, np.random.default_rng(5), depth_rng=np.random.default_rng(6))
    both_packets = [both.observe(tick) for tick in range(70)]
    both.close()
    alone = camera.Camera(None, None, depth_rng=np.random.default_rng(6), colour=False)
    assert len(views) == 1
    for tick, packet in enumerate(both_packets):
        del packet["rgb"]
        lone = alone.observe(tick)
        assert lone.keys() == packet.keys()
        for key, value in packet.items():
            np.testing.assert_array_equal(lone[key], value)
    alone.close()
    alone.close()
    assert not views
    with pytest.raises(RuntimeError, match="closed"):
        alone.observe(70)


def test_depth_stream_is_separate_and_follows_the_sensor_seed():
    base, other = Scenario(19), Scenario(19, sensor_seed=8)
    draws = [base.rng(stream).random() for stream in (10, 11, 12)]
    assert len(set(draws)) == 3
    assert other.rng(12).random() == Scenario(8).rng(12).random() != draws[2]


@pytest.mark.skipif(os.getenv("HMA_TEST_CUDA") != "1", reason="set HMA_TEST_CUDA=1 for OpenGL")
def test_rendered_depth_matches_rays_and_keeps_colour_pixels(machine):  # noqa: F811  # noqa: F811
    model, data = machine.model, machine.data
    bed = np.zeros((200, 200))
    bed[140:150, 80:120] = -0.4
    bed[155:160, 80:120] = 0.5
    update_surface(model, bed)
    kept = model.vis.quality.offsamples
    plain = camera.Camera(machine, None, ideal=True)
    colour = [plain.observe(tick)["rgb"] for tick in range(2)]
    plain.close()
    both = camera.Camera(machine, None, ideal=True, depth_rng=np.random.default_rng(0))
    try:
        packets = [both.observe(tick) for tick in range(2)]
        z = both._range.range()
    finally:
        both.close()
    alone = camera.Camera(
        machine, None, ideal=True, depth_rng=np.random.default_rng(0), colour=False
    )
    try:
        for tick, packet in enumerate(packets):
            np.testing.assert_array_equal(alone.observe(tick)["depth_mm"], packet["depth_mm"])
    finally:
        alone.close()
    assert model.vis.quality.offsamples == kept
    for image, packet in zip(colour, packets, strict=True):
        np.testing.assert_array_equal(packet["rgb"], image)
        seen = packet["depth_mm"] > 0
        assert seen.mean() > 0.4
        np.testing.assert_allclose(packet["depth_mm"][seen] / 1000, z[seen], atol=6e-4)
    upper = data.body("upper")
    turn = upper.xmat.reshape(3, 3) @ MOUNT[:, :3]
    eye = upper.xpos + upper.xmat.reshape(3, 3) @ MOUNT[:, 3]
    groups = np.array([1, 1, 1, 0, 0, 0], np.uint8)
    errors, hit = [], np.zeros(1, np.int32)
    for row in range(4, 180, 8):
        for column in range(4, 320, 8):
            pixel = [column + 0.5, row + 0.5, 1]
            ray = turn @ np.linalg.solve(MATRIX, pixel)
            length = np.linalg.norm(ray)
            distance = mj.mj_ray(model, data, eye, ray / length, groups, 1, -1, hit, None)
            if 0.6 < distance < 8 * length:
                errors.append(z[row, column] - distance / length)
    errors = np.abs(errors)
    assert len(errors) > 500
    assert np.median(errors) < 0.001 and np.mean(errors < 0.01) > 0.97
