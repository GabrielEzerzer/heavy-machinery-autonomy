"""Assumed errors of a stereo depth camera that shares the cab camera's optics.

Disparity noise grows range error with the square of distance. The mount and scale errors stay
fixed for a run. The image comes from the exact mount in camera.py and the reported camera pose is
off by the mount error. Reading camera.mount() instead of the packet would remove that error.
"""

import numpy as np

RANGE_M = (0.6, 8.0)
BASELINE_M = 0.095
MATCH_WIDTH = 848
PIXEL_NOISE, PATCH_NOISE = 0.06, 0.05
DISPARITY_STEP = 1 / 32
EDGE = 0.05
PIXEL_LOSS, PATCH_LOSS, FRAME_LOSS = 0.01, 0.01, 0.03
PATCH = 8
MOUNT_ROTATION_RAD, MOUNT_POSITION_M, SCALE = np.radians(0.15), 0.005, 0.003


def range_noise(z, focal, width):
    """Standard deviation in metres of one depth pixel at z metres, excluding calibration."""
    pixels = np.hypot(PIXEL_NOISE, PATCH_NOISE)
    return pixels * np.square(z) / (focal * MATCH_WIDTH / width * BASELINE_M)


def _rotation(vector):
    angle = np.linalg.norm(vector)
    x, y, z = vector / angle if angle else vector
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * skew @ skew


def _broken(z):
    """Pixels beside an occlusion edge or on a surface seen at a shallow angle."""
    mask = np.zeros(z.shape, bool)
    for axis in (0, 1):
        a, b = (np.moveaxis(x, axis, 0) for x in (z, mask))
        jump = np.abs(np.diff(a, axis=0)) > EDGE * np.minimum(a[1:], a[:-1])
        b[1:] |= jump
        b[:-1] |= jump
    return mask


class DepthSensor:
    """Quantize metres to unsigned millimetres. Zero means no return."""

    def __init__(self, rng, matrix, mount, *, ideal=False):
        self._rng, self._ideal = rng, ideal
        self._matrix = np.array(matrix, float)
        self._scale = 1.0
        self._mount = np.array(mount, float)
        self._held = None
        if not ideal:
            turn = _rotation(rng.normal(0, MOUNT_ROTATION_RAD, 3))
            shift = rng.normal(0, MOUNT_POSITION_M, 3)
            self._scale += rng.normal(0, SCALE)
            self._mount = np.column_stack([turn @ mount[:, :3], mount[:, 3] + shift])

    def expose(self, z, time_s):
        """Return depth from this exposure, or repeat the previous one when the frame is lost."""
        z = np.asarray(z, float)
        lost = False
        if not self._ideal:
            shape, rng = z.shape, self._rng
            coarse = tuple(-(-n // PATCH) for n in shape)
            pixel = rng.normal(0, PIXEL_NOISE, shape)
            patch = rng.normal(0, PATCH_NOISE, coarse)
            holes = rng.random(shape) < PIXEL_LOSS
            gaps = rng.random(coarse) < PATCH_LOSS
            lost = rng.random() < FRAME_LOSS

            def spread(a):
                return a.repeat(PATCH, 0).repeat(PATCH, 1)[: shape[0], : shape[1]]

            focal = self._matrix[0, 0] * MATCH_WIDTH / shape[1] * BASELINE_M
            disparity = focal / (z * self._scale) + pixel + spread(patch)
            disparity = np.rint(disparity / DISPARITY_STEP) * DISPARITY_STEP
            missing = holes | spread(gaps) | _broken(z) | (disparity <= 0)
            z = np.where(missing, 0, focal / np.where(missing, 1, disparity))
        valid = (z >= RANGE_M[0]) & (z <= RANGE_M[1])
        if self._held is None or not lost:
            millimetres = np.rint(1000 * np.where(valid, z, 0)).astype(np.uint16)
            self._held = {"depth_mm": millimetres, "depth_time_s": time_s}
        return self._held | {
            "camera_matrix": self._matrix.copy(),
            "camera_pose": self._mount.copy(),
        }
