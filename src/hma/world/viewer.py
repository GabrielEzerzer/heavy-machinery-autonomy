"""Interactive playback of a fixed-step MuJoCo world."""

import math
import time

import glfw
import mujoco as mj
import numpy as np

_SPEEDS = (0.125, 0.25, 0.5, 1, 2, 4)
_PANEL = (0.09, 0.11, 0.14)
_DIG_TARGET = (4.0, 1.1, 1.2)
_DIG_VIEW = (16.5, 125, -29)
_HEAP = 0.5
_MOUND, _MOUND_BACK, _MOUND_HEIGHT = np.array([0.45, 0.39, 0.32]), -0.75, 0.42
_LOAD_RGBA = (0.46, 0.33, 0.21, 1)


class _Viewer:
    def home(self):
        camera = mj.MjvCamera()
        camera.lookat[:] = (0, 0, 0.55)
        camera.distance, camera.azimuth, camera.elevation = 7, 118, -27
        return camera

    def __init__(self, world):
        self.world = world
        self.options = mj.MjvOption()
        self.camera = self.home()
        self.playing = self.help = False
        self.speed = _SPEEDS.index(1)
        self.last = None
        self.fraction = 0.0
        self.drag = None
        self.rects = []

    def advance(self, now):
        if self.playing and self.last is not None:
            elapsed = min(now - self.last, 0.1)
            dt = getattr(self.world, "frame_dt", self.world.model.opt.timestep)
            self.fraction += elapsed * _SPEEDS[self.speed] / dt
            count = int(self.fraction + 1e-9)
            if count:
                self.world.step(count)
                self.fraction -= count
        self.last = now

    def command(self, key):
        if key == glfw.KEY_SPACE:
            self.playing = not self.playing
        elif key == glfw.KEY_RIGHT:
            self.playing = False
            self.world.step()
        elif key == glfw.KEY_R:
            self.playing = False
            self.world.reset()
        elif key in (glfw.KEY_MINUS, glfw.KEY_KP_SUBTRACT):
            self.speed = max(0, self.speed - 1)
        elif key in (glfw.KEY_EQUAL, glfw.KEY_KP_ADD):
            self.speed = min(len(_SPEEDS) - 1, self.speed + 1)
        elif key == glfw.KEY_HOME:
            self.camera = self.home()
            return
        elif key == glfw.KEY_F1:
            self.help = not self.help
            return
        else:
            return
        self.last = None
        self.fraction = 0.0

    def key(self, window, key, scancode, action, mods):
        if action == glfw.PRESS:
            if key == glfw.KEY_ESCAPE:
                glfw.set_window_should_close(window, True)
            else:
                self.command(key)

    def hit(self, window):
        x, y = glfw.get_cursor_pos(window)
        w, h = glfw.get_window_size(window)
        width, height = glfw.get_framebuffer_size(window)
        if w and h:
            x, y = x * width / w, (h - y) * height / h
            for key, rect, _ in self.rects:
                if 0 <= x - rect.left < rect.width and 0 <= y - rect.bottom < rect.height:
                    return key
        return None

    def mouse(self, window, button, action, mods):
        if action == glfw.RELEASE:
            self.drag = None
            return
        if button == glfw.MOUSE_BUTTON_LEFT:
            key = self.hit(window)
            if key is not None:
                self.command(key)
                return
            motion = mj.mjtMouse.mjMOUSE_ROTATE_V
        elif button in (glfw.MOUSE_BUTTON_RIGHT, glfw.MOUSE_BUTTON_MIDDLE):
            motion = mj.mjtMouse.mjMOUSE_MOVE_V
        else:
            return
        self.drag = motion, *glfw.get_cursor_pos(window)

    def move(self, window, x, y):
        if self.drag:
            motion, x0, y0 = self.drag
            height = max(1, glfw.get_window_size(window)[1])
            self.drag = motion, x, y
            mj.mjv_moveCamera(
                self.world.model, motion, (x - x0) / height, (y - y0) / height, self.camera
            )
            self.camera.elevation = min(-5, self.camera.elevation)
            self.camera.lookat[2] = max(self.min_height, self.camera.lookat[2])

    min_height = 0

    def decorate(self, scene, context):
        pass

    def scroll(self, window, dx, dy):
        mj.mjv_moveCamera(self.world.model, mj.mjtMouse.mjMOUSE_ZOOM, 0, 0.04 * dy, self.camera)
        self.camera.distance = min(25, max(0.25, self.camera.distance))

    def toolbar(self, window, viewport, context):
        state = "Playing" if self.playing else "Paused"
        controls = (
            (glfw.KEY_UNKNOWN, 176, f"{state}   {self.world.data.time:.3f} s"),
            (glfw.KEY_SPACE, 72, "Pause" if self.playing else "Play"),
            (glfw.KEY_RIGHT, 60, "Step"),
            (glfw.KEY_R, 64, "Reset"),
            (glfw.KEY_MINUS, 36, "-"),
            (glfw.KEY_UNKNOWN, 60, f"{_SPEEDS[self.speed]}x"),
            (glfw.KEY_EQUAL, 36, "+"),
            (glfw.KEY_HOME, 64, "Home"),
            (glfw.KEY_F1, 56, "Keys"),
        )
        self.panel(window, viewport, context, controls)
        if self.help:
            mj.mjr_overlay(
                mj.mjtFont.mjFONT_NORMAL,
                mj.mjtGridPos.mjGRID_TOPLEFT,
                viewport,
                "Space\nRight arrow\nR\n- / +\nHome\nLeft drag\nRight drag\nWheel\nF1\nEsc",
                "Play / pause\nStep\nReset\nSpeed\nCamera home\nOrbit\nPan\nZoom\nKeys\nClose",
                context,
            )

    def panel(self, window, viewport, context, *rows):
        width = max(sum(size for _, size, _ in row) for row in rows)
        scale = min(
            glfw.get_window_content_scale(window)[0],
            viewport.width / (width + 16),
            viewport.height / 320,
        )
        font = 50 * max(2, min(6, int(2 * scale)))
        if font != context.fontScale:
            mj.mjr_changeFont(font, context)
        self.rects.clear()
        for i, controls in enumerate(rows):
            span = round(sum(size for _, size, _ in controls) * scale)
            left = (viewport.width - span) // 2
            bottom, height = round((16 + 38 * i) * scale), round(36 * scale)
            mj.mjr_rectangle(mj.MjrRect(left, bottom, span, height), *_PANEL, 1)
            offset = 0
            for key, size, label in controls:
                start = left + round(offset * scale)
                offset += size
                rect = mj.MjrRect(start, bottom, left + round(offset * scale) - start - 1, height)
                self.rects.append((key, rect, label))
        hover = self.hit(window)
        for key, rect, label in self.rects:
            color = _PANEL
            if key != glfw.KEY_UNKNOWN:
                color = (0.23, 0.29, 0.35) if key == hover else (0.15, 0.18, 0.22)
                if key == glfw.KEY_SPACE:
                    color = (0.06, 0.47, 0.37) if key == hover else (0.04, 0.38, 0.3)
            mj.mjr_label(rect, mj.mjtFont.mjFONT_NORMAL, label, *color, 1, 1, 1, 1, context)


class _Cycle(_Viewer):
    def home(self):
        camera = mj.MjvCamera()
        camera.lookat[:] = (3.0, 1.3, 1.9)
        camera.distance, camera.azimuth, camera.elevation = 11, 135, -18
        return camera

    def advance(self, now):
        super().advance(now)
        if self.world.finished:
            self.playing = False

    def command(self, key):
        if key == glfw.KEY_SPACE and self.world.finished:
            self.world.reset()
        super().command(key)

    def toolbar(self, window, viewport, context):
        from hma.world.cycle import NEAR_LIFT_KG, command

        super().toolbar(window, viewport, context)
        if self.help:
            return
        d = self.world.data
        phase = command(d.time, self.world.combined)[0]
        source = "Replay" if self.world.trace is not None else self.world.device
        load = "Overload" if self.world.payload == NEAR_LIFT_KG else "Retained load"
        mj.mjr_overlay(
            mj.mjtFont.mjFONT_NORMAL,
            mj.mjtGridPos.mjGRID_TOPLEFT,
            viewport,
            f"ZX120    {source}\n{load}\nBase speed\nSwing\nTip height",
            f"{phase}\n{self.world.payload} kg\n{np.linalg.norm(d.qvel[:3]):.2f} m/s\n"
            f"{np.degrees(d.qpos[7]):.1f} deg\n{d.site('bucket_tip').xpos[2]:.2f} m",
            context,
        )
        if self.world.hydraulic:
            from hma.world.hydraulic import track_loads

            s = self.world.reading
            left, right = track_loads(self.world.model, d) / 1000
            status = "Limited" if s["limited"] else "Available"
            mj.mjr_overlay(
                mj.mjtFont.mjFONT_NORMAL,
                mj.mjtGridPos.mjGRID_TOPRIGHT,
                viewport,
                "Supply\nPressure\nFlow\nShaft\nL / R kN",
                f"{status}\n{s['rail'] / 1e6:.1f} MPa\n{s['flow'].sum() * 60000:.0f} L/min\n"
                f"{s['shaft'] / 1000:.1f} kW\n{left:.1f} / {right:.1f}",
                context,
            )


def _projected_radius(mass, density):
    """Project a 60 mm thick sheet. Subdividing a packet preserves total projected area."""
    return np.sqrt(mass / (density * 0.06 * np.pi))


def _material(world, scene):
    if world.particles.size:
        identity = np.eye(3).ravel()
        colour = np.array(_LOAD_RGBA, np.float32)
        for packet in world.particles:
            radius = _projected_radius(packet[3], world.soil.density)
            grain = scene.geoms[scene.ngeom]
            mj.mjv_initGeom(
                grain,
                mj.mjtGeom.mjGEOM_SPHERE,
                np.full(3, radius),
                packet[:3],
                identity,
                colour,
            )
            grain.category, grain.castshadow = mj.mjtCatBit.mjCAT_DECOR, 0
            grain.specular, grain.shininess = 0.0, 0.0
            scene.ngeom += 1
    carried = float(world.inventory[1])
    if carried <= 0 or scene.ngeom >= scene.maxgeom:
        return
    size = min(1.15, np.cbrt(carried / world.soil.density / _HEAP)) * _MOUND
    bucket = world.data.body("bucket")
    rotation = bucket.xmat.reshape(3, 3)
    load = scene.geoms[scene.ngeom]
    mj.mjv_initGeom(
        load,
        mj.mjtGeom.mjGEOM_ELLIPSOID,
        size,
        bucket.xpos + rotation @ (_MOUND_BACK + size[0], 0, _MOUND_HEIGHT),
        rotation.ravel(),
        np.array(_LOAD_RGBA, np.float32),
    )
    load.category, load.specular, load.shininess = mj.mjtCatBit.mjCAT_DECOR, 0.05, 0.1
    scene.ngeom += 1


class _Dig(_Cycle):
    def __init__(self, world):
        super().__init__(world)
        self.shown = None
        self.scale = None
        self.start = 0.0 if world.job is None else world.job.bed(world._dx)

    def home(self):
        camera = mj.MjvCamera()
        camera.lookat[:] = _DIG_TARGET
        camera.distance, camera.azimuth, camera.elevation = _DIG_VIEW
        return camera

    def decorate(self, scene, context):
        from hma.world.surface import paint

        model = self.world.model
        for geom in scene.geoms[: scene.ngeom]:
            if geom.objtype == mj.mjtObj.mjOBJ_GEOM and model.geom_bodyid[geom.objid] == 0:
                geom.castshadow = 0
        size_z = model.hfield_size[model.hfield("soil").id, 2]
        if self.scale != size_z or not np.array_equal(self.shown, model.hfield_data):
            paint(model, self.start)
            mj.mjr_uploadHField(model, context, model.hfield("soil").id)
            texture = model.mat_texid[model.mat("soil").id, mj.mjtTextureRole.mjTEXROLE_RGB]
            mj.mjr_uploadTexture(model, context, texture)
            self.shown = model.hfield_data.copy()
            self.scale = size_z
        _material(self.world, scene)

    def toolbar(self, window, viewport, context):
        _Viewer.toolbar(self, window, viewport, context)
        if self.help:
            return
        w = self.world
        excavated, carried, spill, dumped = w.inventory
        left, right = np.asarray(w.loads) / 1000
        mj.mjr_overlay(
            mj.mjtFont.mjFONT_NORMAL,
            mj.mjtGridPos.mjGRID_TOPLEFT,
            viewport,
            f"ZX120    {w.device}\nSoil\nIn bucket\nIn flight\nReleased\nSpill\nExcavated",
            f"{w.stage}\n{w.material.replace('-', ' ')}\n{carried:,.0f} kg"
            f"\n{w.airborne:,.0f} kg\n{dumped:,.0f} kg"
            f"\n{spill:,.0f} kg\n{excavated:,.0f} kg",
            context,
        )
        mj.mjr_overlay(
            mj.mjtFont.mjFONT_NORMAL,
            mj.mjtGridPos.mjGRID_TOPRIGHT,
            viewport,
            "Tracks L / R\nForce at tool\nShaft",
            f"{left:.1f} / {right:.1f} kN\n{w.tool_force / 1000:.1f} kN\n{w.shaft / 1000:.1f} kW",
            context,
        )


class _Support(_Viewer):
    def home(self):
        camera = mj.MjvCamera()
        if self.world.side_reach:
            camera.lookat[:] = (0, 3.2, 1.35)
            camera.distance, camera.azimuth, camera.elevation = 14.5, -28, -16
        else:
            camera.lookat[:] = (1.25, 0, 1.5)
            camera.distance, camera.azimuth, camera.elevation = 10, -118, -14
        return camera

    def toolbar(self, window, viewport, context):
        from hma.world.support import reactions

        super().toolbar(window, viewport, context)
        if self.help:
            return
        model, data = self.world.model, self.world.data
        left, right = reactions(model, data)
        height = data.body("base").xpos[2] * 1000
        mj.mjr_overlay(
            mj.mjtFont.mjFONT_NORMAL,
            mj.mjtGridPos.mjGRID_TOPRIGHT,
            viewport,
            "ZX120    Locked joints\nBase height\nLeft track\nRight track\nTotal support",
            f"CPU snapshot\n{height:+.2f} mm\n{left / 1000:.2f} kN\n"
            f"{right / 1000:.2f} kN\n{(left + right) / 1000:.2f} kN",
            context,
        )


class _Inspector(_Viewer):
    min_height = -6
    pairs = (
        (glfw.KEY_A, glfw.KEY_Q),
        (glfw.KEY_S, glfw.KEY_W),
        (glfw.KEY_D, glfw.KEY_E),
        (glfw.KEY_G, glfw.KEY_T),
    )

    def __init__(self, world):
        from hma.world.excavator import POSES

        super().__init__(world)
        self.poses = POSES
        self.options.sitegroup[:] = 0
        self.select("Ready")

    def select(self, name):
        if not self.world.pose(np.radians(self.poses[name])):
            raise RuntimeError(f"Preset {name} has insufficient clearance")
        self.grade()
        self.label = name
        self.frame()

    def grade(self):
        below = self.world.below_grade
        self.options.geomgroup[2] = not below
        self.options.geomgroup[4] = below

    def frame(self):
        data = self.world.data
        points = np.vstack(
            ([-2.2, -1.3, 0], [2.2, 1.3, 3.5], data.xpos, data.site("bucket_tip").xpos)
        )
        low, high = points.min(axis=0), points.max(axis=0)
        self.camera.lookat[:] = (high + low) / 2
        self.camera.lookat[2] -= 0.035 * (high[2] - low[2])
        self.camera.distance = max(
            10, (high[2] - low[2] + 1) * 1.65, np.linalg.norm((high - low)[:2]) * 1.28
        )
        self.camera.azimuth = math.degrees(data.qpos[0]) - (118 if self.label == "Ready" else 90)
        self.camera.elevation = -16 if self.label == "Ready" else -7

    def command(self, key):
        if glfw.KEY_1 <= key < glfw.KEY_1 + len(self.poses):
            self.select(tuple(self.poses)[key - glfw.KEY_1])
        elif key == glfw.KEY_R:
            self.select("Ready")
        elif key == glfw.KEY_HOME:
            self.frame()
        elif key == glfw.KEY_F1:
            self.help = not self.help
        else:
            for i, (minus, plus) in enumerate(self.pairs):
                if key in (minus, plus):
                    q = self.world.data.qpos.copy()
                    q[i] += math.radians(1 if key == plus else -1)
                    if i:
                        q[i] = np.clip(q[i], *self.world.model.jnt_range[i])
                    else:
                        q[i] = math.remainder(q[i], math.tau)
                    if self.world.pose(q):
                        self.grade()
                        self.label = "Manual"
                    else:
                        self.label = "Clearance limit"
                    break

    def key(self, window, key, scancode, action, mods):
        if action == glfw.REPEAT and any(key in pair for pair in self.pairs):
            self.command(key)
        else:
            super().key(window, key, scancode, action, mods)

    def toolbar(self, window, viewport, context):
        data = self.world.data
        joints = []
        for i, (minus, plus) in enumerate(self.pairs):
            name = self.world.model.joint(i).name.title()
            joints.extend(
                (
                    (minus, 28, "-"),
                    (glfw.KEY_UNKNOWN, 94, f"{name} {math.degrees(data.qpos[i]):.0f}"),
                    (plus, 28, "+"),
                )
            )
        presets = [(glfw.KEY_1 + i, 78, f"{i + 1} {label}") for i, label in enumerate(self.poses)]
        presets.extend(((glfw.KEY_HOME, 74, "Frame"), (glfw.KEY_F1, 58, "Keys")))
        self.panel(window, viewport, context, joints, presets)
        x, y, z = data.site("bucket_tip").xpos
        left, right = (
            f"ZX120    {self.label}\nTip radius\nTip height",
            (f"Kinematics\n{math.hypot(x, y):.3f} m\n{z:+.3f} m"),
        )
        if not self.options.geomgroup[2]:
            left += "\nBelow grade"
            right += "\nGrid hidden"
        if self.help:
            left += "\nA/Q   S/W\nD/E   G/T\n1 to 6   R\nDrag L/R   Wheel\nHome   Esc"
            right += "\nSwing   Boom\nArm   Bucket\nPoses   Reset\nOrbit/Pan   Zoom\nFrame   Close"
        mj.mjr_overlay(
            mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_TOPLEFT, viewport, left, right, context
        )


def lighting(scene):
    """Let the grid receive shadows without casting one onto itself."""
    for geom in scene.geoms[: scene.ngeom]:
        if geom.type == mj.mjtGeom.mjGEOM_PLANE:
            geom.castshadow = 0


def _viewer(world):
    if hasattr(world, "pose"):
        return _Inspector(world)
    return {"support": _Support, "cycle": _Cycle, "dig": _Dig}.get(world.scene, _Viewer)(world)


def _draw(viewer, window, scene, context, viewport):
    world = viewer.world
    mj.mjv_updateScene(
        world.model, world.data, viewer.options, None, viewer.camera, mj.mjtCatBit.mjCAT_ALL, scene
    )
    if isinstance(viewer, (_Inspector, _Support, _Cycle)):
        lighting(scene)
    viewer.decorate(scene, context)
    if isinstance(viewer, _Inspector):
        width, height = viewport.width, viewport.height
        inset = round(
            100 * min(glfw.get_window_content_scale(window)[0], width / 616, height / 320)
        )
        mj.mjr_render(mj.MjrRect(0, inset, width, height - inset), scene, context)
        mj.mjr_rectangle(mj.MjrRect(0, 0, width, inset), *_PANEL, 1)
    else:
        mj.mjr_render(viewport, scene, context)
    viewer.toolbar(window, viewport, context)


def _scene(world):
    packets = 30 * world.hz if getattr(world, "scene", None) == "dig" else 0
    return mj.MjvScene(world.model, maxgeom=world.model.ngeom + 100 + packets)


class Offscreen:
    """Render the interactive view and readouts of the current state from a hidden window."""

    def __init__(self, world, width=1280, height=800):
        if not glfw.init():
            raise RuntimeError("Could not initialise GLFW")
        self.window = self.context = None
        try:
            glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
            self.window = glfw.create_window(width, height, "HMA World", None, None)
            if not self.window:
                raise RuntimeError("Could not create a hidden OpenGL window")
            glfw.make_context_current(self.window)
            self.viewer = _viewer(world)
            self.scene = _scene(world)
            self.context = mj.MjrContext(world.model, mj.mjtFontScale.mjFONTSCALE_100)
            mj.mjr_resizeOffscreen(width, height, self.context)
            mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, self.context)
            self.viewport = mj.MjrRect(0, 0, width, height)
        except Exception:
            if self.window:
                self.close()
            else:
                glfw.terminate()
            raise

    def frame(self) -> np.ndarray:
        """Return the current state as top-down rows of RGB pixels."""
        glfw.make_context_current(self.window)
        _draw(self.viewer, self.window, self.scene, self.context, self.viewport)
        rgb = np.empty((self.viewport.height, self.viewport.width, 3), np.uint8)
        mj.mjr_readPixels(rgb, None, self.viewport, self.context)
        return rgb[::-1]

    def close(self):
        if self.window:
            if self.context is not None:
                self.context.free()
            glfw.destroy_window(self.window)
            glfw.terminate()
            self.window = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def run(world) -> None:
    if not glfw.init():
        raise RuntimeError("Could not initialise GLFW")
    try:
        glfw.window_hint(glfw.SAMPLES, 4)
        window = glfw.create_window(1280, 800, "HMA World", None, None)
        if not window:
            raise RuntimeError("Could not open the MuJoCo viewer")
        glfw.set_window_size_limits(window, 640, 360, glfw.DONT_CARE, glfw.DONT_CARE)
        glfw.make_context_current(window)
        glfw.swap_interval(1)
        viewer = _viewer(world)
        glfw.set_key_callback(window, viewer.key)
        glfw.set_mouse_button_callback(window, viewer.mouse)
        glfw.set_cursor_pos_callback(window, viewer.move)
        glfw.set_scroll_callback(window, viewer.scroll)
        scene = _scene(world)
        context = mj.MjrContext(world.model, mj.mjtFontScale.mjFONTSCALE_100)
        try:
            while not glfw.window_should_close(window):
                width, height = glfw.get_framebuffer_size(window)
                if not width or not height or glfw.get_window_attrib(window, glfw.ICONIFIED):
                    viewer.last = None
                    glfw.wait_events()
                    continue
                viewer.advance(time.perf_counter())
                _draw(viewer, window, scene, context, mj.MjrRect(0, 0, width, height))
                glfw.swap_buffers(window)
                if viewer.playing:
                    glfw.poll_events()
                else:
                    glfw.wait_events()
        finally:
            context.free()
    finally:
        glfw.terminate()
