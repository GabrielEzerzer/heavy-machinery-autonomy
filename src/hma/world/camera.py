"""Colour view from the front of the cab, depth of the same exposure, or both.
Mount, optics and sensor errors are assumed.
"""

from collections import deque

import mujoco as mj
import numpy as np

from hma.world.articulation import sync
from hma.world.depth import DepthSensor
from hma.world.dig import FPS
from hma.world.surface import _GROUND, update_surface
from hma.world.viewer import _material, _scene

WIDTH, HEIGHT = 320, 180
FOV_Y_DEG = 60.0
MOUNT_M = (1.18, 0.78, 1.52)
_YAW, _DOWN = np.radians([-15, 24])
_HEADING = np.array([np.cos(_YAW), np.sin(_YAW), 0])
_FORWARD = np.cos(_DOWN) * _HEADING - [0, 0, np.sin(_DOWN)]
_UP = np.sin(_DOWN) * _HEADING + [0, 0, np.cos(_DOWN)]


def pose(world, q, v, height, inventory, particles):
    """Set the machine and soil that the next exposure draws."""
    world.data.qpos[:], world.data.qvel[:] = q, v
    sync(world.model, world.data)
    update_surface(world.model, height)
    world.inventory = inventory
    world.particles = particles[particles[:, 3] > 0]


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


def intrinsics():
    """Pinhole matrix in pixels, with x right, y down and pixel centres at half integers."""
    focal = HEIGHT / 2 / np.tan(np.radians(FOV_Y_DEG / 2))
    return np.array([[focal, 0, WIDTH / 2], [0, focal, HEIGHT / 2], [0, 0, 1]])


def mount():
    """Optical axes (right, down, forward) and position in the upper structure, shaped (3, 4)."""
    return np.column_stack([np.cross(_FORWARD, _UP), -_UP, _FORWARD, MOUNT_M])


class _CabView:
    def __init__(self, world, *, samples=None):
        self.world = world
        self.scene = _scene(world)
        self.viewport = mj.MjrRect(0, 0, WIDTH, HEIGHT)
        self.gl = mj.GLContext(WIDTH, HEIGHT)
        self.context = None
        quality = world.model.vis.quality
        kept = quality.offsamples
        try:
            if samples is not None:
                quality.offsamples = samples
            with self.gl.as_current():
                self.context = mj.MjrContext(world.model, mj.mjtFontScale.mjFONTSCALE_100)
                mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, self.context)
        except Exception:
            self.close()
            raise
        finally:
            quality.offsamples = kept

    def _render(self, rgb, depth):
        model = self.world.model
        _update_scene(self.world, self.scene)
        with self.gl.as_current():
            mj.mjr_uploadHField(model, self.context, model.hfield("soil").id)
            mj.mjr_render(self.viewport, self.scene, self.context)
            mj.mjr_readPixels(rgb, depth, self.viewport, self.context)

    def frame(self):
        rgb = np.empty((HEIGHT, WIDTH, 3), np.uint8)
        self._render(rgb, None)
        return rgb[::-1]

    def close(self):
        if self.context is not None:
            with self.gl.as_current():
                self.context.free()
            self.context = None
        self.gl.free()


class _DepthView(_CabView):
    """A separate buffer with one central sample per pixel.

    The colour buffer averages several samples and its resolved depth comes from one off centre.
    Sharing its OpenGL state would change the colour image.
    """

    def __init__(self, world):
        super().__init__(world, samples=0)
        self.context.readDepthMap = mj.mjtDepthMap.mjDEPTH_ZEROFAR
        self.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0

    def range(self):
        """Metres along the optical axis at pixel centres."""
        buffer = np.empty((HEIGHT, WIDTH), np.float32)
        self._render(None, buffer)
        eye = self.scene.camera[0]
        near, far = float(eye.frustum_near), float(eye.frustum_far)
        return near * far / (near + buffer[::-1].astype(float) * (far - near))


class Views:
    """Drawing buffers for one camera, or for the cameras of several worlds in turn."""

    def __init__(self, world, *, colour=True, depth=False):
        self.colour = self.depth = None
        try:
            self.colour = _CabView(world) if colour else None
            self.depth = _DepthView(world) if depth else None
        except Exception:
            self.close()
            raise

    def close(self):
        for view in (self.colour, self.depth):
            if view is not None:
                view.close()
        self.colour = self.depth = None


class Camera:
    """Sample at 16 Hz with one frame of delay. Ideal mode samples every tick without delay.

    A depth generator adds a depth image of each exposure. A dropped depth frame repeats the last
    one with its own source time while colour continues. Depth alone skips drawing the colour image
    and keeps the same clock and depth noise. A camera closes the views it opened, never views it
    was given.
    """

    def __init__(self, world, rng, *, ideal=False, depth_rng=None, colour=True, views=None):
        if not colour and depth_rng is None:
            raise ValueError("Expected colour, depth or both")
        self._closed = False
        self._owned = (
            Views(world, colour=colour, depth=depth_rng is not None) if views is None else None
        )
        shown = views or self._owned
        self._view, self._range = shown.colour, shown.depth
        self._rng = rng
        self._ideal = ideal
        self._frames = deque(maxlen=1 if ideal else 2)
        self._tick = 0
        self._depth = None
        if depth_rng is not None:
            self._depth = DepthSensor(depth_rng, intrinsics(), mount(), ideal=ideal)

    @property
    def exposing(self):
        return self._ideal or self._tick % 2 == 0

    def observe(self, tick):
        """Return the last delivered exposure, holding the reset image during startup."""
        if self._closed:
            raise RuntimeError("Camera is closed")
        if type(tick) is not int or tick != self._tick:
            raise ValueError(f"Expected camera tick {self._tick}")
        if self.exposing:
            frame = {"camera_time_s": tick / FPS}
            if self._view is not None:
                rgb = self._view.frame()
                if not self._ideal:
                    noise = self._rng.normal(0, 2, rgb.shape)
                    rgb = np.clip(np.rint(rgb + noise), 0, 255).astype(np.uint8)
                frame["rgb"] = rgb
            if self._depth is not None:
                frame.update(self._depth.expose(self._range.range(), tick / FPS))
            self._frames.append(frame)
        self._tick += 1
        return {
            key: value.copy() if isinstance(value, np.ndarray) else value
            for key, value in self._frames[0].items()
        }

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self._owned is not None:
            self._owned.close()
        self._frames.clear()
