"""Turn delivered instrument and depth packets into posed, masked depth in a local map frame.

The map frame is the base frame when the machine first stands still, before any exposure is used.
Its origin is on the ground under the swing axis, x forward, y left. The tracks must stay parked.
Gyro and accelerometer changes supply tilt. Base translation and yaw are assumed zero because no
sensor here observes them. The machine model holds nominal dimensions and no simulator state.
"""

from collections import Counter, deque
from functools import lru_cache
from typing import NamedTuple

import mujoco as mj
import numpy as np

from hma.machine.kinematics import SWING_HEIGHT
from hma.world.dig import FPS
from hma.world.drive import RADIUS
from hma.world.excavator import Excavator

STILL_TICKS = 16
GYRO_JITTER, FORCE_JITTER = 0.012, 0.15
TILT_GAIN = 0.05
MAX_AGE_S, MAX_TILT, MAX_TRAVEL_M = 0.25, np.radians(5), 0.05
MACHINE_MARGIN, BUCKET_MARGIN = 0.06, 0.15


class Exposure(NamedTuple):
    """Depth in metres is NaN without a return. Machine pixels still block the view behind them."""

    time_s: float
    depth: np.ndarray
    machine: np.ndarray
    matrix: np.ndarray
    pose: np.ndarray


class Tool(NamedTuple):
    """Bucket surface points in the map frame and the pitch of the bucket below horizontal."""

    time_s: float
    points: np.ndarray
    pitch: float


def rays(matrix, shape):
    """Direction of each pixel centre in the optical frame, scaled to unit depth. Read-only."""
    return _rays(matrix[0, 0], matrix[1, 1], matrix[0, 2], matrix[1, 2], tuple(shape))


@lru_cache(maxsize=4)
def _rays(fx, fy, cx, cy, shape):
    rows, columns = np.indices(shape)
    out = np.stack([(columns + 0.5 - cx) / fx, (rows + 0.5 - cy) / fy, np.ones(shape)], axis=-1)
    out.flags.writeable = False
    return out


def _tilt(roll, pitch):
    cr, sr, cp, sp = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch)
    return np.array([[cp, sp * sr, sp * cr], [0, cr, -sr], [-sp, cp * sr, cp * cr]])


class Onboard:
    """Feed every packet in delivery order. Repeated samples and images are used once."""

    def __init__(self):
        self._rig = Excavator()
        m = self._rig.model
        boom, bucket = m.body("boom").id, m.body("bucket").id
        self._bucket_id = bucket
        hull = (m.geom_group == 3) & (m.geom_bodyid == boom)
        seen = (m.geom_group != 3) & (m.geom_bodyid > 0) & (m.geom_dataid != m.mesh("boom").id)
        self._boxes = np.flatnonzero(hull | seen)
        self._margin = np.where(m.geom_bodyid[self._boxes] == bucket, BUCKET_MARGIN, MACHINE_MARGIN)
        self._middle = m.geom_aabb[self._boxes, :3]
        self._half = m.geom_aabb[self._boxes, 3:] + self._margin[:, None]
        cloud = []
        for i in np.flatnonzero((m.geom_bodyid == bucket) & (m.geom_group != 3)):
            if m.geom_dataid[i] >= 0:
                mesh = m.geom_dataid[i]
                start, count = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
                turn = np.empty(9)
                mj.mju_quat2Mat(turn, m.geom_quat[i])
                cloud.append(
                    m.mesh_vert[start : start + count] @ turn.reshape(3, 3).T + m.geom_pos[i]
                )
        cloud = np.concatenate(cloud)
        self._bucket = cloud[np.unique(np.round(cloud / 0.08), axis=0, return_index=True)[1]]
        self._window = deque(maxlen=STILL_TICKS)
        self._history = deque(maxlen=2 * FPS)
        self._last_sample = self._last_image = -np.inf
        self._angles = None
        self.start_s = None
        self.now_s = 0.0
        self.refused = Counter()
        depth, *tiles = self._metres(np.zeros((1, 1), np.uint16))
        self._masked(depth, *tiles, np.eye(3), np.eye(3), np.zeros(3), np.zeros(4))

    def geometry(self, joint):
        """Posed model and data, mask geom IDs and bucket points in the bucket frame.

        The model and data belong to this rig. Its next pose updates the data in place.
        """
        self._rig._place(joint)
        return self._rig.model, self._rig.data, self._boxes.copy(), self._bucket.copy()

    def bucket(self, joint):
        """Bucket surface points in the base frame for these joint angles."""
        d = self._rig.data
        d.qpos[:] = joint
        mj.mj_kinematics(self._rig.model, d)
        turn = d.xmat[self._bucket_id].reshape(3, 3)
        return self._bucket @ turn.T + d.xpos[self._bucket_id]

    def _start(self, time_s, packet):
        gyro, force = packet["gyro"], packet["specific_force"]
        self._window.append((gyro, force))
        if len(self._window) < STILL_TICKS:
            return
        rates, forces = (np.array(a) for a in zip(*self._window, strict=True))
        if (np.ptp(rates, axis=0) > GYRO_JITTER).any() or (
            np.ptp(forces, axis=0) > FORCE_JITTER
        ).any():
            return
        self._bias, level = rates.mean(axis=0), forces.mean(axis=0)
        self._gravity = np.linalg.norm(level)
        self._level = level
        self._track = packet["track"].copy()
        self._angles = np.zeros(2)
        self.start_s = time_s

    def _instruments(self, packet):
        time_s = float(packet["timestamp"][0])
        if time_s <= self._last_sample:
            return None
        elapsed = time_s - self._last_sample
        self._last_sample = self.now_s = time_s
        if self.start_s is None:
            self._start(time_s, packet)
            if self.start_s is None:
                return None
        else:
            self._angles += (packet["gyro"][:2] - self._bias[:2]) * elapsed
            change = (packet["specific_force"] - self._level) / self._gravity
            leaning = np.array([change[1], -change[0]])
            self._angles += TILT_GAIN * (leaning - self._angles)
        moved = np.abs(packet["track"] - self._track).max() * RADIUS > MAX_TRAVEL_M
        level = _tilt(*self._angles)
        joint = packet["joint"].copy()
        self._history.append((time_s, joint, level, moved or np.abs(self._angles).max() > MAX_TILT))
        return Tool(time_s, self.bucket(joint) @ level.T, float(joint[1:].sum()))

    def _inside(self, points, square, k):
        """Indices of the points inside padded box k. Always pass the whole cloud."""
        d, m = self._rig.data, self._rig.model
        i, margin = self._boxes[k], self._margin[k]
        axes = d.geom_xmat[i].reshape(3, 3)
        half = m.geom_aabb[i, 3:] + margin
        centre = d.geom_xpos[i] + axes @ m.geom_aabb[i, :3]
        near = np.flatnonzero(square - 2 * points @ centre < half @ half - centre @ centre)
        if not len(near):
            return near
        return near[(np.abs((points[near] - centre) @ axes) < half).all(axis=1)]

    def _masked(self, depth, near, far, matrix, turn, position, joint):
        """Pixels whose return lies inside a padded box, for a camera at turn and position.

        The compiled loop tests each box on the pixels it can cover. A box with a return within
        rounding of a face is decided by _inside on the whole cloud, because the last bits of a
        matrix product can depend on how its rows are grouped.
        """
        from hma.world.mapping import hide

        self._rig._place(joint)
        d = self._rig.data
        grid = rays(matrix, depth.shape)
        machine, unsure = np.zeros(depth.shape, bool), np.empty(len(self._boxes), bool)
        boxes = self._boxes, d.geom_xpos, d.geom_xmat, self._middle, self._half
        hide(
            depth, near, far, grid[0, :, 0].copy(), grid[:, 0, 1].copy(), matrix,
            (turn, position), boxes, machine, unsure,
        )  # fmt: skip
        if unsure.any():
            valid = np.isfinite(depth)
            points = (grid[valid] * depth[valid, None]) @ turn.T + position
            square, mask = np.einsum("ij,ij->i", points, points), machine[valid]
            for k in np.flatnonzero(unsure):
                mask[self._inside(points, square, k)] = True
            machine[valid] = mask
        return machine

    def _metres(self, image):
        """Depth in metres, NaN without a return, and the nearest and farthest of each tile."""
        from hma.world.mapping import TILE, metres

        depth = np.empty(image.shape)
        near, far = np.empty((2, *(-(-n // TILE) for n in image.shape)))
        metres(image, depth, near, far)
        return depth, near, far

    def _exposure(self, packet):
        time_s = packet["depth_time_s"]
        if time_s <= self._last_image:
            self.refused["held"] += 1
            return None
        if time_s > self.now_s:
            self.refused["unaligned"] += 1
            return None
        self._last_image = time_s
        if self.start_s is None or time_s < self.start_s:
            self.refused["starting"] += 1
            return None
        if self.now_s - time_s > MAX_AGE_S:
            self.refused["stale"] += 1
            return None
        match = [row for row in self._history if abs(row[0] - time_s) < 0.25 / FPS]
        if not match:
            self.refused["unaligned"] += 1
            return None
        _, joint, level, moved = match[0]
        if moved:
            self.refused["moved"] += 1
            return None
        depth, near, far = self._metres(packet["depth_mm"])
        c, s = np.cos(joint[0]), np.sin(joint[0])
        swing = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        mount = packet["camera_pose"]
        turn = swing @ mount[:, :3]
        position = swing @ mount[:, 3] + [0, 0, SWING_HEIGHT]
        machine = self._masked(depth, near, far, packet["camera_matrix"], turn, position, joint)
        pose = np.column_stack([level @ turn, level @ position])
        return Exposure(time_s, depth, machine, packet["camera_matrix"], pose)

    def update(self, packet):
        """Return the bucket at the latest sample and a new exposure. Either can be None."""
        return self._instruments(packet), self._exposure(packet)
