"""Assumed errors of a stereo depth camera that shares the cab camera's optics.

Disparity noise grows range error with the square of distance. The mount and scale errors stay
fixed for a run. The image comes from the exact mount in camera.py and the reported camera pose is
off by the mount error. Reading camera.mount() instead of the packet would remove that error.
"""

import numpy as np
from numba import njit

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


@njit(cache=True, nogil=True, error_model="numpy")
def _measure(z, focal, scale, pixel, patch, holes, gaps, limits, out):
    """Write what the camera reports of true ranges in metres, as millimetres.

    Pixels beside an occlusion edge, or on a surface seen at a shallow angle, give no return.
    """
    pixel_noise, pixel_loss, patch_loss, step, jump, near, far = limits
    rows, columns = z.shape
    coarse, seen = np.empty(columns), np.empty(columns)
    blank, edge = np.empty(columns, np.bool_), np.zeros(columns + 1, np.bool_)
    broken = np.zeros((rows + 1, columns), np.bool_)
    for i in range(rows - 1):
        for j in range(columns):
            a, b = z[i, j], z[i + 1, j]
            broken[i + 1, j] = np.abs(b - a) > jump * (a if a < b else b)
    for i in range(rows):
        if i % PATCH == 0:
            for j in range(columns):
                coarse[j] = patch[i // PATCH, j // PATCH]
                blank[j] = gaps[i // PATCH, j // PATCH] < patch_loss
        for j in range(columns):
            blur = focal / (z[i, j] * scale) + pixel_noise * pixel[i, j] + coarse[j]
            seen[j] = np.rint(blur / step) * step
        for j in range(columns - 1):
            a, b = z[i, j], z[i, j + 1]
            edge[j + 1] = np.abs(b - a) > jump * (a if a < b else b)
        for j in range(columns):
            r = focal / seen[j]
            good = (seen[j] > 0) & (r >= near) & (r <= far) & (holes[i, j] >= pixel_loss)
            seen[j] = np.rint(1000 * (r if good else 0.0))
        for j in range(columns):
            lost = blank[j] | broken[i, j] | broken[i + 1, j] | edge[j] | edge[j + 1]
            out[i, j] = 0 if lost else np.uint16(np.int32(seen[j]))


class DepthSensor:
    """Quantize metres to unsigned millimetres. Zero means no return."""

    def __init__(self, rng, matrix, mount, *, ideal=False):
        self._rng, self._ideal = rng, ideal
        self._matrix = np.array(matrix, float)
        self._scale = 1.0
        self._mount = np.array(mount, float)
        self._held = self._drawn = self._ready = None
        if not ideal:
            turn = _rotation(rng.normal(0, MOUNT_ROTATION_RAD, 3))
            shift = rng.normal(0, MOUNT_POSITION_M, 3)
            self._scale += rng.normal(0, SCALE)
            self._mount = np.column_stack([turn @ mount[:, :3], mount[:, 3] + shift])

    def draw(self, shape):
        """Take the random numbers of the next exposure early, while its image is being drawn."""
        if self._ideal or self._ready:
            return
        rng, coarse = self._rng, tuple(-(-n // PATCH) for n in shape)
        if self._drawn is None or self._drawn[0].shape != shape:
            self._drawn = np.empty(shape), np.empty(shape)
        pixel, holes = self._drawn
        rng.standard_normal(out=pixel)
        patch = rng.normal(0, PATCH_NOISE, coarse)
        rng.random(out=holes)
        self._ready = pixel, patch, holes, rng.random(coarse), rng.random() < FRAME_LOSS

    def expose(self, z, time_s):
        """Return depth from this exposure, or repeat the previous one when the frame is lost."""
        z = np.ascontiguousarray(z, float)
        lost = False
        if self._ideal:
            valid = (z >= RANGE_M[0]) & (z <= RANGE_M[1])
            millimetres = np.rint(1000 * np.where(valid, z, 0)).astype(np.uint16)
        else:
            self.draw(z.shape)
            (*numbers, lost), self._ready = self._ready, None
            lost = lost and self._held is not None
            millimetres = np.empty(z.shape, np.uint16)
            focal = self._matrix[0, 0] * MATCH_WIDTH / z.shape[1] * BASELINE_M
            limits = PIXEL_NOISE, PIXEL_LOSS, PATCH_LOSS, DISPARITY_STEP, EDGE, *RANGE_M
            _measure(z, focal, self._scale, *numbers, limits, millimetres)
        if not lost:
            self._held = {"depth_mm": millimetres, "depth_time_s": time_s}
        return self._held | {
            "camera_matrix": self._matrix.copy(),
            "camera_pose": self._mount.copy(),
        }
