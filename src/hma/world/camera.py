"""Monocular view from the front of the cab. Mount, optics and sensor errors are assumed."""

from collections import deque

import mujoco as mj
import numpy as np

from hma.world.dig import FPS
from hma.world.surface import _GROUND
from hma.world.viewer import _material, _scene

WIDTH, HEIGHT = 320, 180
FOV_Y_DEG = 60.0
MOUNT_M = (1.18, 0.78, 1.52)
_YAW, _DOWN = np.radians([-15, 24])
_HEADING = np.array([np.cos(_YAW), np.sin(_YAW), 0])
_FORWARD = np.cos(_DOWN) * _HEADING - [0, 0, np.sin(_DOWN)]
_UP = np.sin(_DOWN) * _HEADING + [0, 0, np.cos(_DOWN)]


def _update_scene(world, scene):
    upper = world.data.body("upper")
    rotation = upper.xmat.reshape(3, 3)
    for eye in scene.camera:
        eye.pos[:] = upper.xpos + rotation @ MOUNT_M
        eye.forward[:] = rotation @ _FORWARD
        eye.up[:] = rotation @ _UP
        eye.frustum_near, eye.frustum_far = 0.03, 100
        eye.frustum_top = eye.frustum_near * np.tan(np.radians(FOV_Y_DEG / 2))
        eye.frustum_bottom = -eye.frustum_top
    camera = mj.MjvCamera()
    camera.type = mj.mjtCamera.mjCAMERA_USER
    options = mj.MjvOption()
    options.sitegroup[:] = 0
    mj.mjv_updateScene(
        world.model, world.data, options, None, camera, mj.mjtCatBit.mjCAT_ALL, scene
    )
    for geom in scene.geoms[: scene.ngeom]:
        if geom.objtype == mj.mjtObj.mjOBJ_GEOM and world.model.geom_bodyid[geom.objid] == 0:
            geom.castshadow = 0
        if geom.type == mj.mjtGeom.mjGEOM_HFIELD:
            geom.matid = geom.texid = -1
            geom.rgba[:3] = _GROUND
    _material(world, scene)


class _CabView:
    def __init__(self, world):
        self.world = world
        self.scene = _scene(world)
        self.viewport = mj.MjrRect(0, 0, WIDTH, HEIGHT)
        self.gl = mj.GLContext(WIDTH, HEIGHT)
        self.context = None
        try:
            with self.gl.as_current():
                self.context = mj.MjrContext(world.model, mj.mjtFontScale.mjFONTSCALE_100)
                mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, self.context)
        except Exception:
            self.close()
            raise

    def frame(self):
        model = self.world.model
        _update_scene(self.world, self.scene)
        rgb = np.empty((HEIGHT, WIDTH, 3), np.uint8)
        with self.gl.as_current():
            mj.mjr_uploadHField(model, self.context, model.hfield("soil").id)
            mj.mjr_render(self.viewport, self.scene, self.context)
            mj.mjr_readPixels(rgb, None, self.viewport, self.context)
        return rgb[::-1]

    def close(self):
        if self.context is not None:
            with self.gl.as_current():
                self.context.free()
            self.context = None
        self.gl.free()


class Camera:
    """Sample at 16 Hz with one frame of delay. Ideal mode samples every tick without delay."""

    def __init__(self, world, rng, *, ideal=False):
        self._view = _CabView(world)
        self._rng = rng
        self._ideal = ideal
        self._frames = deque(maxlen=1 if ideal else 2)
        self._tick = 0

    @property
    def exposing(self):
        return self._ideal or self._tick % 2 == 0

    def observe(self, tick):
        """Return the last delivered exposure, holding the reset image during startup."""
        if self._view is None:
            raise RuntimeError("Camera is closed")
        if type(tick) is not int or tick != self._tick:
            raise ValueError(f"Expected camera tick {self._tick}")
        if self.exposing:
            rgb = self._view.frame()
            if not self._ideal:
                noise = self._rng.normal(0, 2, rgb.shape)
                rgb = np.clip(np.rint(rgb + noise), 0, 255).astype(np.uint8)
            self._frames.append((tick / FPS, rgb))
        self._tick += 1
        time_s, rgb = self._frames[0]
        return {"rgb": rgb.copy(), "camera_time_s": time_s}

    def close(self):
        if self._view is not None:
            self._view.close()
            self._view = None
            self._frames.clear()
