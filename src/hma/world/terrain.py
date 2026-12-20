"""Two-way coupling to ground columns. MuJoCo spatial velocities use the root subtree COM.
For the bucket, transform the force back to that origin before projecting onto joint axes.
"""

import mujoco as mj
import numpy as np
import warp as wp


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
def _clear(
    mask: wp.array(dtype=wp.bool),
    height: wp.array3d(dtype=float),
    compaction: wp.array3d(dtype=float),
    wrench: wp.array2d(dtype=wp.spatial_vector),
    loads: wp.array2d(dtype=float),
):
    w, i, j = wp.tid()
    if mask[w]:
        height[w, i, j] = 0.0
        compaction[w, i, j] = 0.0
        if i == 0 and j < 2:
            wrench[w, j] = wp.spatial_vector()
            loads[w, j] = 0.0


class Terrain:
    def __init__(self, model, count, dx, device):
        from hma.world.cutting import Cutting
        from hma.world.footprint import Footprint

        if model.npair or model.geom_contype.any() or model.nv != 20:
            raise ValueError("Digging requires the tracked model without rigid contacts")
        self.base = model.body("base").id
        self.bucket = model.body("bucket").id
        self.device = wp.get_device(device)
        self.count = count
        self.dx = dx
        n = round(20 / dx)
        dt = model.opt.timestep
        with wp.ScopedDevice(self.device):
            self.height = wp.zeros((count, n, n), dtype=float)
            self.compaction = wp.zeros_like(self.height)
            self.pose = wp.empty((count, 2), dtype=wp.transform)
            self.velocity = wp.empty((count, 2), dtype=wp.spatial_vector)
            self.wrench = wp.zeros_like(self.velocity)
            self.tracks = Footprint(count, dx, dt, self.device)
            self.tool = Cutting(count, dx, dt, self.device)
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
                ],
            )
            self.tool.reset(mask)

    def _contact(self, velocity, applied):
        args = self.height, self.compaction, self.pose, self.velocity
        self.tracks.apply(*args, velocity, applied)
        self.wrench.zero_()
        self.tool.apply(*args, self.wrench)

    def apply(self, d):
        args = [self.base, self.bucket, d.xpos]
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
        self._contact(d.qvel, d.qfrc_applied)
        wp.launch(
            _project,
            (self.count, 10),
            [*args, d.subtree_com, self.wrench, d.cdof, d.qfrc_applied],
        )

    def apply_cpu(self, model, d):
        """Use native MuJoCo for the reference kinematics and Jacobian transpose."""
        with wp.ScopedDevice(self.device):
            pose, velocity = self.pose.numpy()[0], self.velocity.numpy()[0]
            speed = np.empty(6)
            for k, body in enumerate((self.base, self.bucket)):
                pose[k, :3] = d.xpos[body]
                pose[k, 3:] = d.xquat[body, [1, 2, 3, 0]]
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
