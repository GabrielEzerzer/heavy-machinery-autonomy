from types import SimpleNamespace

import glfw
import mujoco as mj
import pytest

from hma.world.physics import World
from hma.world.viewer import _Support, _Viewer


class _World:
    def __init__(self):
        self.model = mj.MjModel.from_xml_string("""
            <mujoco>
              <option timestep="0.01"/>
              <worldbody><body pos="0 0 1"><freejoint/><geom size=".1"/></body></worldbody>
            </mujoco>
        """)
        self.data = mj.MjData(self.model)
        self.batches = []

    def step(self, count=1):
        self.batches.append(count)
        mj.mj_step(self.model, self.data, nstep=count)

    def reset(self):
        mj.mj_resetData(self.model, self.data)


def test_playback_batches_whole_steps_and_drops_stalled_time():
    view = _Viewer(_World())
    view.advance(0)
    view.advance(30)
    view.command(glfw.KEY_SPACE)
    for now in (60, 60.006, 60.035, 60.04, 90, 90.01):
        view.advance(now)
    assert view.world.batches == [3, 1, 10, 1]
    assert view.world.data.time == pytest.approx(0.15)


def test_pause_resume_step_and_reset_discard_elapsed_time():
    view = _Viewer(_World())
    view.key(None, glfw.KEY_SPACE, 0, glfw.PRESS, 0)
    view.key(None, glfw.KEY_SPACE, 0, glfw.REPEAT, 0)
    view.advance(0)
    view.advance(0.019)
    view.command(glfw.KEY_SPACE)
    view.advance(60)
    view.command(glfw.KEY_SPACE)
    view.advance(90)
    view.advance(90.002)
    assert view.world.batches == [1]
    view.command(glfw.KEY_RIGHT)
    view.advance(100)
    assert not view.playing
    assert view.world.batches == [1, 1]
    assert view.world.data.qvel[2] < 0
    view.command(glfw.KEY_SPACE)
    view.command(glfw.KEY_R)
    view.advance(110)
    assert not view.playing
    assert view.world.data.time == view.world.data.qvel[2] == 0
    assert view.world.data.qpos[2] == 1


def test_speed_limits_and_rate_changes():
    view = _Viewer(_World())
    view.command(glfw.KEY_SPACE)
    view.advance(0)
    for i, key in enumerate((glfw.KEY_MINUS, glfw.KEY_EQUAL), start=1):
        for _ in range(10):
            view.command(key)
        view.advance(i)
        view.advance(i + 0.08)
    assert view.world.batches == [1, 32]


def test_toolbar_clicks_and_camera_drags_in_window_coordinates(monkeypatch):
    view = _Viewer(_World())
    monkeypatch.setattr(glfw, "get_window_size", lambda w: (640, 360))
    monkeypatch.setattr(glfw, "get_framebuffer_size", lambda w: (1280, 720))
    monkeypatch.setattr(glfw, "get_window_content_scale", lambda w: (2, 2))
    monkeypatch.setattr(glfw, "get_cursor_pos", lambda w: (220, 326))
    monkeypatch.setattr(mj, "mjr_rectangle", lambda *args: None)
    monkeypatch.setattr(mj, "mjr_label", lambda *args: None)
    view.toolbar(None, mj.MjrRect(0, 0, 1280, 720), SimpleNamespace(fontScale=200))
    view.mouse(None, glfw.MOUSE_BUTTON_LEFT, glfw.PRESS, 0)
    assert view.playing and view.drag is None

    monkeypatch.setattr(glfw, "get_cursor_pos", lambda w: (320, 180))
    home = view.camera
    azimuth, target = home.azimuth, home.lookat.copy()
    for button in (glfw.MOUSE_BUTTON_LEFT, glfw.MOUSE_BUTTON_RIGHT):
        view.mouse(None, button, glfw.PRESS, 0)
        view.move(None, 350, 200)
        view.mouse(None, button, glfw.RELEASE, 0)
    view.scroll(None, 0, 1)
    assert view.camera.azimuth != azimuth
    assert (view.camera.lookat != target).any()
    assert view.camera.distance < 7
    view.command(glfw.KEY_HOME)
    assert view.camera.azimuth == azimuth
    assert view.camera.lookat == pytest.approx(target)
    assert view.camera.distance == 7


def test_support_readout_and_camera_reset(monkeypatch):
    view = _Support(World("support", device="cpu", side_reach=True))
    overlays = []
    monkeypatch.setattr(view, "panel", lambda *args: None)
    monkeypatch.setattr(mj, "mjr_overlay", lambda *args: overlays.append(args[4].splitlines()))
    view.toolbar(None, None, None)
    assert overlays[-1][1:] == ["+20.00 mm", "0.00 kN", "0.00 kN", "0.00 kN"]
    view.world.step(256)
    view.toolbar(None, None, None)
    left, right, total = overlays[-1][-3:]
    assert total == "117.72 kN"
    assert float(left.split()[0]) > float(right.split()[0])
    view.command(glfw.KEY_F1)
    view.toolbar(None, None, None)
    assert len(overlays) == 3 and "Reset" in overlays[-1]
    target = view.camera.lookat.copy()
    view.camera.lookat[:] = 0
    view.command(glfw.KEY_HOME)
    assert view.camera.lookat == pytest.approx(target)


def test_camera_keeps_ground_in_view_at_extreme_inputs(monkeypatch):
    view = _Viewer(World(device="cpu"))
    monkeypatch.setattr(glfw, "get_window_size", lambda w: (640, 360))
    monkeypatch.setattr(glfw, "get_framebuffer_size", lambda w: (640, 360))
    monkeypatch.setattr(glfw, "get_cursor_pos", lambda w: (320, 180))
    view.mouse(None, glfw.MOUSE_BUTTON_LEFT, glfw.PRESS, 0)
    view.move(None, 320, -200)
    assert view.camera.elevation < 0
    view.scroll(None, 0, -200)
    model = view.world.model
    assert 7 < view.camera.distance < model.stat.extent * model.vis.map.fogend
