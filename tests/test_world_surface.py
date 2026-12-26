import xml.etree.ElementTree as ET

import glfw
import mujoco as mj
import numpy as np
import pytest

from hma.world.material import SAND
from hma.world.scenario import Scenario
from hma.world.surface import add_surface, heights, paint, update_surface
from hma.world.viewer import Offscreen, _Dig, _viewer

_XML = """
<mujoco>
  <option timestep="0.01"/>
  <worldbody>
    <body name="bucket" pos="1 0 .05"><freejoint/><geom type="sphere" size=".1" mass="2"/></body>
  </worldbody>
</mujoco>
"""


def _model(dx=0.1, surface=True):
    root = ET.fromstring(_XML)
    if surface:
        add_surface(root, dx)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class _World:
    scene = "dig"
    material = "sand"
    soil = SAND
    job = None

    def __init__(self):
        self.model = _model()
        self.data = mj.MjData(self.model)
        self.device = "Replay"
        self.stage = "Dig"
        self.inventory = np.array([1234.0, 0, 35, 1199])
        self.particles = np.empty((0, 4))
        self.airborne = 0.0
        self.loads = np.array([61200.0, 58900])
        self.tool_force, self.shaft = 14300.0, 41250.0
        self.finished = False
        self.resets = 0
        self.reset()

    def step(self, count=1):
        self.data.time += count * self.model.opt.timestep

    def reset(self):
        self.resets += 1
        mj.mj_resetData(self.model, self.data)
        update_surface(self.model, np.zeros((200, 200)))
        mj.mj_forward(self.model, self.data)


def _ray(model, data, x, y):
    return mj.mj_ray(
        model,
        data,
        np.array([x, y, 3.0]),
        np.array([0, 0, -1.0]),
        None,
        1,
        -1,
        np.array([-1], np.int32),
    )


@pytest.mark.parametrize("dx", [0.1, 0.05, 0.025])
def test_surface_is_visual_and_maps_cells_to_world(dx):
    model, plain = _model(dx), _model(surface=False)
    n = round(20 / dx)
    assert (model.hfield_nrow[0], model.hfield_ncol[0]) == (n, n)
    assert model.body_mass == pytest.approx(plain.body_mass)
    assert model.body_inertia == pytest.approx(plain.body_inertia)
    ground = model.geom_bodyid == 0
    assert ground.sum() == 5 and not (model.geom_contype | model.geom_conaffinity)[ground].any()

    height = np.zeros((n, n))
    ix, iy = n * 7 // 10, n // 5
    height[ix, iy] = 1.5
    update_surface(model, height)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    x, y = (np.array([ix, iy]) + 0.5 - n / 2) * dx
    assert _ray(model, data, x, y) == pytest.approx(1.5)
    assert _ray(model, data, x, y + dx) == pytest.approx(3)
    assert _ray(model, data, x + 12, y) == pytest.approx(3)
    assert heights(model) == pytest.approx(height, abs=1e-6)

    mj.mj_step(model, data, nstep=20)
    assert data.ncon == 0
    assert data.qacc[2] == pytest.approx(-9.81)


def test_surface_rejects_bad_input_and_clips_range():
    with pytest.raises(ValueError, match="cell size"):
        add_surface(ET.fromstring(_XML), 0.2)
    model = _model()
    for bad in (np.zeros((200, 199)), np.full((200, 200), np.nan)):
        with pytest.raises(ValueError, match="Expected finite heights"):
            update_surface(model, bad)
    height = np.zeros((200, 200))
    height[0, 0], height[-1, -1] = 5, -5
    update_surface(model, height)
    assert heights(model)[0, 0] == pytest.approx(5)
    assert heights(model)[-1, -1] == pytest.approx(-2)


def test_paint_marks_cut_and_fill_against_the_baseline():
    model = _model()
    height = np.zeros((200, 200))
    height[120, 30], height[60, 150] = -0.5, 0.3
    update_surface(model, height)
    paint(model, np.zeros((200, 200)))
    rgb = model.tex_data.reshape(200, 200, 3)[::-1].transpose(1, 0, 2).astype(int)
    ground, cut, fill = rgb[125, 35], rgb[120, 30], rgb[60, 150]
    assert ground.sum() > fill.sum() > cut.sum()
    assert (fill[0] > fill[1] > fill[2]) and (cut[0] > cut[1] > cut[2])
    paint(model, height)
    assert (
        rgb[120, 30] != model.tex_data.reshape(200, 200, 3)[::-1].transpose(1, 0, 2)[120, 30]
    ).any()


def _scene(view):
    w = view.world
    scene = mj.MjvScene(w.model, maxgeom=w.model.ngeom + 10)
    mj.mjv_updateScene(
        w.model, w.data, view.options, None, view.camera, mj.mjtCatBit.mjCAT_ALL, scene
    )
    return scene


def test_dig_view_uploads_changed_soil_and_draws_measured_load_only(monkeypatch):
    uploads = []
    monkeypatch.setattr(mj, "mjr_uploadHField", lambda m, c, i: uploads.append(("hfield", i)))
    monkeypatch.setattr(mj, "mjr_uploadTexture", lambda m, c, i: uploads.append(("texture", i)))
    world = _World()
    view = _viewer(world)
    assert isinstance(view, _Dig) and not view.playing

    scene = _scene(view)
    count = scene.ngeom
    view.decorate(scene, None)
    assert len(uploads) == 2 and scene.ngeom == count
    bodies = world.model.geom_bodyid
    assert [bool(g.castshadow) for g in scene.geoms[:count]] == [
        bodies[g.objid] != 0 for g in scene.geoms[:count]
    ]
    view.decorate(_scene(view), None)
    assert len(uploads) == 2

    height = np.zeros((200, 200))
    height[100:110, 100:110] = -0.4
    update_surface(world.model, height)
    world.step(5)
    world.inventory[1] = 800
    scene = _scene(view)
    view.decorate(scene, None)
    assert len(uploads) == 4 and scene.ngeom == count + 1
    load = scene.geoms[count]
    assert load.type == mj.mjtGeom.mjGEOM_ELLIPSOID
    assert np.linalg.norm(load.pos - world.data.body("bucket").xpos) < 0.8
    texture = world.model.tex_data.copy()
    world.model.tex_data[:] = 0
    world.inventory[1] = 0
    world.particles = np.array([[1.0, 2.0, 3.0, 1.0]])
    scene = _scene(view)
    _Dig(world).decorate(scene, None)
    np.testing.assert_array_equal(world.model.tex_data, texture)
    assert scene.ngeom == count + 1
    assert scene.geoms[count].pos == pytest.approx([1.0, 2.0, 3.0])
    assert len(uploads) == 6


def test_dig_view_colours_only_what_changed_since_the_site_was_laid_out(monkeypatch):
    monkeypatch.setattr(mj, "mjr_uploadHField", lambda *_: None)
    monkeypatch.setattr(mj, "mjr_uploadTexture", lambda *_: None)
    world = _World()

    def soil():
        _Dig(world).decorate(_scene(_viewer(world)), None)
        return world.model.tex_data.reshape(200, 200, 3)[::-1].transpose(1, 0, 2).copy()

    level = soil()
    world.job, world._dx = Scenario(7), 0.1
    bed = world.job.bed(0.1)
    assert np.ptp(bed) > 0.05
    update_surface(world.model, bed)
    np.testing.assert_array_equal(soil(), level)
    bed[120, 30] -= 0.5
    update_surface(world.model, bed)
    assert np.argwhere((soil() != level).any(axis=2)).tolist() == [[120, 30]]


def test_offscreen_failure_terminates_glfw(monkeypatch):
    calls = []
    monkeypatch.setattr(glfw, "init", lambda: True)
    monkeypatch.setattr(glfw, "terminate", lambda: calls.append("closed"))
    monkeypatch.setattr(glfw, "window_hint", lambda *_: None)

    def fail(*args):
        raise TypeError("Invalid width")

    monkeypatch.setattr(glfw, "create_window", fail)
    with pytest.raises(TypeError, match="Invalid width"):
        Offscreen(None)
    assert calls == ["closed"]


def test_dig_readout_pauses_at_finish_and_resets_like_a_cycle(monkeypatch):
    world = _World()
    view = _Dig(world)
    overlays = []
    monkeypatch.setattr(view, "panel", lambda *args: None)
    monkeypatch.setattr(mj, "mjr_overlay", lambda *args: overlays.append(args[3:5]))
    world.inventory[1] = 312
    view.toolbar(None, None, None)
    labels, values = overlays[0]
    assert labels.splitlines()[0] == "ZX120    Replay"
    assert values.splitlines() == ["Dig", "sand", "312 kg", "0 kg", "1,199 kg", "35 kg", "1,234 kg"]
    assert overlays[1][1].splitlines() == ["61.2 / 58.9 kN", "14.3 kN", "41.2 kW"]
    view.command(glfw.KEY_F1)
    view.toolbar(None, None, None)
    assert len(overlays) == 3 and "Reset" in overlays[-1][1]

    view.command(glfw.KEY_SPACE)
    view.advance(0)
    world.finished = True
    view.advance(0.02)
    assert not view.playing
    view.command(glfw.KEY_SPACE)
    assert world.resets == 2 and view.playing
    view.command(glfw.KEY_R)
    assert world.resets == 3 and not view.playing
    view.camera.lookat[:] = 0
    view.command(glfw.KEY_HOME)
    assert view.camera.lookat == pytest.approx((4.0, 1.1, 1.2))
