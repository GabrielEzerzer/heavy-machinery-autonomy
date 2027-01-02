"""Two-way coupling to ground columns. MuJoCo spatial velocities use the root subtree COM.
For the bucket, transform the force back to that origin before projecting onto joint axes.
"""

import mujoco as mj
import numpy as np
import warp as wp

from hma.machine.mass import GAUGE, SHOE_WIDTH, TRACK_HEIGHT, TUMBLER
from hma.world import column
from hma.world.faults import MachineFault
from hma.world.material import SAND
from hma.world.surface import CELL_SIZES


@wp.kernel
def _motion(
    base: int,
    bucket: int,
    x: wp.array2d(dtype=wp.vec3),
    q: wp.array2d(dtype=wp.quat),
    com: wp.array2d(dtype=wp.vec3),
    cvel: wp.array2d(dtype=wp.spatial_vector),
    pose: wp.array2d(dtype=wp.transform),
    velocity: wp.array2d(dtype=wp.spatial_vector),
):
    w, part = wp.tid()
    i = base if part == 0 else bucket
    r = q[w, i]
    pose[w, part] = wp.transform(x[w, i], wp.quat(r[1], r[2], r[3], r[0]))
    omega = wp.spatial_top(cvel[w, i])
    v = wp.spatial_bottom(cvel[w, i]) + wp.cross(omega, x[w, i] - com[w, base])
    velocity[w, part] = wp.spatial_vector(omega, v)


@wp.kernel
def _guard_pose(
    ids: wp.vec3i,
    x: wp.array2d[wp.vec3],
    q: wp.array2d[wp.quat],
    pose: wp.array2d[wp.transform],
):
    w, k = wp.tid()
    i = ids[k]
    r = q[w, i]
    pose[w, 2 + k] = wp.transform(x[w, i], wp.quat(r[1], r[2], r[3], r[0]))


@wp.kernel(module="unique", module_options={"fuse_fp": False})
def _resistance(
    wrench: wp.array2d[wp.spatial_vector],
    inventory: wp.array2d[wp.float64],
    resistance: wp.array[float],
):
    """Round the weight as in cutting before adding it back to the vertical force."""
    w = wp.tid()
    force = wp.spatial_bottom(wrench[w, 1])
    force[2] += 9.81 * float(inventory[w, 1])
    resistance[w] = wp.length(force)


@wp.kernel
def _project(
    base: int,
    bucket: int,
    x: wp.array2d(dtype=wp.vec3),
    com: wp.array2d(dtype=wp.vec3),
    wrench: wp.array2d(dtype=wp.spatial_vector),
    cdof: wp.array2d(dtype=wp.spatial_vector),
    applied: wp.array2d(dtype=float),
):
    w, j = wp.tid()
    tool = wrench[w, 1]
    force = wp.spatial_bottom(tool)
    torque = wp.spatial_top(tool) + wp.cross(x[w, bucket] - com[w, base], force)
    applied[w, j] += wp.dot(cdof[w, j], wp.spatial_vector(torque, force))


@wp.kernel
def _bounds(
    pose: wp.array2d(dtype=wp.transform),
    height: wp.array3d(dtype=float),
    dx: float,
    lower: wp.vec3,
    upper: wp.vec3,
    invalid: wp.array(dtype=wp.bool),
):
    w = wp.tid()
    base = pose[w, 0]
    if wp.transform_vector(base, wp.vec3(0.0, 0.0, 1.0))[2] < 0.5:
        invalid[w] = True
        return
    for k in range(8):
        x = float(k % 2) * 2.0 - 1.0
        y = float((k // 2) % 2) * 2.0 - 1.0
        z = float(k // 4)
        track = wp.transform_point(
            base,
            wp.vec3(
                x * (TUMBLER + TRACK_HEIGHT * 0.5), y * (GAUGE + SHOE_WIDTH) * 0.5, z * TRACK_HEIGHT
            ),
        )
        bucket = wp.transform_point(
            pose[w, 1],
            wp.vec3(
                wp.where(x > 0.0, upper[0], lower[0]),
                wp.where(y > 0.0, upper[1], lower[1]),
                wp.where(z > 0.0, upper[2], lower[2]),
            ),
        )
        lo = wp.min(track, bucket)
        hi = wp.max(track, bucket)
        if (
            not wp.isfinite(lo)
            or not wp.isfinite(hi)
            or lo[2] < -2.0
            or lo[0] <= -10.0
            or lo[1] <= -10.0
            or hi[0] >= 10.0
            or hi[1] >= 10.0
        ):
            invalid[w] = True
            return
    for j in range(9):
        belly = wp.transform_point(
            base, wp.vec3(float(j % 3 - 1) * 0.75, float(j // 3 - 1) * 0.55, 0.42)
        )
        i = wp.clamp(int((belly[0] + 10.0) / dx), 0, height.shape[1] - 1)
        j = wp.clamp(int((belly[1] + 10.0) / dx), 0, height.shape[2] - 1)
        if height[w, i, j] > belly[2]:
            invalid[w] = True


@wp.kernel
def _belly(
    pose: wp.array2d[wp.transform],
    height: wp.array3d[float],
    dx: float,
    reach: int,
    half: wp.vec2,
    invalid: wp.array[wp.bool],
):
    """Compare each column whose centre stands under the belly with the belly's height there."""
    w, a, b = wp.tid()
    base = pose[w, 0]
    belly = wp.transform_point(base, wp.vec3(0.0, 0.0, 0.42))
    up = wp.transform_vector(base, wp.vec3(0.0, 0.0, 1.0))
    n = height.shape[1]
    i = int(wp.floor((belly[0] + 10.0) / dx)) + a - reach
    j = int(wp.floor((belly[1] + 10.0) / dx)) + b - reach
    if up[2] < 0.5 or i < 0 or j < 0 or i >= n or j >= n:
        return
    x = (float(i) - 0.5 * float(n - 1)) * dx - belly[0]
    y = (float(j) - 0.5 * float(n - 1)) * dx - belly[1]
    z = -(up[0] * x + up[1] * y) / up[2]
    at = wp.quat_rotate_inv(wp.transform_get_rotation(base), wp.vec3(x, y, z))
    if wp.abs(at[0]) <= half[0] and wp.abs(at[1]) <= half[1]:
        if height[w, i, j] > belly[2] + z:
            invalid[w] = True


@wp.kernel
def _clear(
    mask: wp.array(dtype=wp.bool),
    height: wp.array3d(dtype=float),
    compaction: wp.array3d(dtype=float),
    wrench: wp.array2d(dtype=wp.spatial_vector),
    loads: wp.array2d(dtype=float),
    invalid: wp.array(dtype=wp.bool),
    peak: wp.array2d[float],
    guard: wp.array[int],
    resistance: wp.array[float],
):
    w, i, j = wp.tid()
    if mask[w]:
        height[w, i, j] = 0.0
        compaction[w, i, j] = 0.0
        if i == 0 and j == 0:
            invalid[w] = False
            guard[w] = 0
            resistance[w] = 0.0
        if i == 0 and j < 2:
            peak[w, j] = 0.0
            wrench[w, j] = wp.spatial_vector()
            loads[w, j] = 0.0


SOIL = "height", "compaction", "inventory", "airborne"
_BELLY = 0.75, (GAUGE - SHOE_WIDTH) / 2


class Terrain:
    def __init__(self, model, count, dx, device, soil=SAND):
        from hma.world.avalanche import Avalanche
        from hma.world.cutting import Cutting
        from hma.world.footprint import Footprint
        from hma.world.idle import Idle
        from hma.world.monitor import ContactScreen
        from hma.world.payload import Payload
        from hma.world.shell import Shell

        if model.npair or model.geom_contype.any() or model.nv != 20:
            raise ValueError("Digging requires the tracked model without rigid contacts")
        if type(count) is not int or count < 1:
            raise ValueError("Expected a positive world count")
        if dx not in CELL_SIZES or model.hfield_nrow[model.hfield("soil").id] != round(20 / dx):
            raise ValueError("Expected the same cell size as the model")
        self.model = model
        self.dt = model.opt.timestep
        self.base = model.body("base").id
        self.bucket = model.body("bucket").id
        self.guards = tuple(model.body(name).id for name in ("arm", "boom", "upper"))
        self.device = wp.get_device(device)
        self.count = count
        self.dx = dx
        n = round(20 / dx)
        dt = model.opt.timestep
        with wp.ScopedDevice(self.device):
            self.height = wp.zeros((count, n, n), dtype=float)
            self.compaction = wp.zeros_like(self.height)
            self.pose = wp.empty((count, 5), dtype=wp.transform)
            self.velocity = wp.empty((count, 2), dtype=wp.spatial_vector)
            self.wrench = wp.zeros_like(self.velocity)
            self.resistance = wp.zeros(count, dtype=float)
            self.tracks = Footprint(count, dx, dt, self.device, soil)
            self.tool = Cutting(count, dx, dt, self.device, soil)
            self.shell = Shell(model, count, dx, dt, self.device, soil, self.tool)
            points = self.shell.steel.points.numpy()
            self.bounds = (wp.vec3(*points.min(axis=0)), wp.vec3(*points.max(axis=0)))
            self.invalid = wp.zeros(count, dtype=wp.bool)
            self.screen = ContactScreen(self)
            self.payload = Payload(count, dt, self.device)
            self.slopes = Avalanche(
                count, dx, dt, self.device, soil, self.bounds, self.shell.bed.zone, self.tool
            )
            self.idle = Idle(self)
            self.tool.busy = self.shell.bed.busy = self.slopes.busy = self.idle.busy
            if self.device.is_cpu:
                self._v = wp.empty((1, model.nv), dtype=float)
                self._f = wp.empty_like(self._v)

    def reset(self, mask=None):
        with wp.ScopedDevice(self.device):
            if mask is None:
                mask = np.ones(self.count, dtype=bool)
            if mask.shape != (self.count,) or mask.dtype != bool:
                raise ValueError("Expected one boolean per world")
            wp.launch(
                _clear,
                self.height.shape,
                [
                    wp.array(mask, dtype=wp.bool),
                    self.height,
                    self.compaction,
                    self.wrench,
                    self.tracks.loads,
                    self.invalid,
                    self.screen.peak,
                    self.screen.guard,
                    self.resistance,
                ],
            )
            self.tracks.reset(mask)
            self.tool.reset(mask)
            self.shell.reset(mask)
            self.payload.reset(mask)
            self.slopes.reset(mask)

    def contact_cells(self):
        """The heights within every column, where a column is divided."""
        if self.shell.bed.parts == 1:
            return None
        return column.spread(self.height, self.tool._subcells)

    def _check_pose(self):
        wp.launch(
            _bounds,
            self.count,
            [self.pose, self.height, self.dx, *self.bounds, self.invalid],
            device=self.device,
        )
        reach = int(np.ceil(np.hypot(*_BELLY) / self.dx))
        wp.launch(
            _belly,
            (self.count, 2 * reach + 1, 2 * reach + 1),
            [self.pose, self.height, self.dx, reach, wp.vec2(*_BELLY), self.invalid],
            device=self.device,
        )
        self.screen.observe()
        if self.device.is_cpu:
            self.check()

    def _contact(self, velocity, applied):
        self._check_pose()
        args = self.height, self.compaction, self.pose, self.velocity
        self.tracks.apply(*args, velocity, applied)
        self.wrench.zero_()
        self.idle.look()
        self.tool.aim(self.pose, self.velocity)
        self.slopes.tick()
        wp.capture_if(self.idle.any, on_true=self._bucket)
        self.slopes.relax(self.height, self.compaction, self.pose)

    def _bucket(self):
        """All that the bucket and its soil do in a step. Nothing here changes an idle site."""
        args = self.height, self.compaction, self.pose, self.velocity, self.wrench
        self.tool.cut(*args)
        self.shell.apply(*args)
        inputs = [self.wrench, self.tool.inventory, self.resistance]
        wp.launch(_resistance, self.count, inputs, device=self.device)
        self.payload.apply(
            self.pose, self.velocity, self.tool.inventory, self.wrench, flight=self.tool._flight
        )
        self.slopes.steel(self.height, self.pose, self.shell.steel)

    def check(self):
        invalid = np.flatnonzero(self.invalid.numpy())
        if invalid.size:
            raise MachineFault(
                f"Outside the soil bed, overturned or grounded in worlds {invalid}. Discard run."
            )
        self.screen.check()
        if self.device.is_cuda:
            self.tool.check()

    def _motion(self, d):
        if d.qvel.shape != (self.count, self.model.nv) or d.qvel.device != self.device:
            raise ValueError("Machine state does not match the terrain")
        args = [self.base, self.bucket, d.xpos]
        wp.launch(
            _guard_pose, (self.count, 3), [wp.vec3i(*self.guards), d.xpos, d.xquat, self.pose]
        )
        wp.launch(
            _motion,
            (self.count, 2),
            [
                *args,
                d.xquat,
                d.subtree_com,
                d.cvel.view(wp.spatial_vector),
                self.pose,
                self.velocity,
            ],
        )

    def pose_end(self, d):
        if self.device.is_cpu:
            self._pose_cpu(d)
        else:
            self._motion(d)
        self._check_pose()

    def check_end(self, d):
        self.pose_end(d)
        if self.device.is_cuda:
            self.check()

    def apply(self, d):
        self._motion(d)
        self._contact(d.qvel, d.qfrc_applied)
        wp.launch(
            _project,
            (self.count, 10),
            [self.base, self.bucket, d.xpos, d.subtree_com, self.wrench, d.cdof, d.qfrc_applied],
        )

    def _pose_cpu(self, d):
        pose = self.pose.numpy()[0]
        for k, body in enumerate((self.base, self.bucket, *self.guards)):
            pose[k, :3] = d.xpos[body]
            pose[k, 3:] = d.xquat[body, [1, 2, 3, 0]]

    def apply_cpu(self, model, d):
        """Use native MuJoCo for the reference kinematics and Jacobian transpose."""
        if (
            self.count != 1
            or not self.device.is_cpu
            or model is not self.model
            or self.dt != model.opt.timestep
        ):
            raise ValueError("Expected one matching CPU machine")
        with wp.ScopedDevice(self.device):
            self._pose_cpu(d)
            velocity = self.velocity.numpy()[0]
            speed = np.empty(6)
            for k, body in enumerate((self.base, self.bucket)):
                mj.mj_objectVelocity(model, d, mj.mjtObj.mjOBJ_XBODY, body, speed, 0)
                velocity[k] = speed
            self._v.numpy()[0] = d.qvel
            self._f.zero_()
            self._contact(self._v, self._f)
            d.qfrc_applied[:] = self._f.numpy()[0]
            wrench = self.wrench.numpy()[0, 1].astype(float)
            mj.mj_applyFT(
                model,
                d,
                wrench[3:],
                wrench[:3],
                d.xpos[self.bucket],
                self.bucket,
                d.qfrc_applied,
            )
