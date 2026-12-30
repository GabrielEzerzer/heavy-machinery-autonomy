"""Persistent surfaces at several heights per 50 mm column, fused from posed depth.

A surface keeps its height, random variance, calibration allowance and last sighting. It goes when
the camera sees through it. Contact with the bucket withdraws it until a new view replaces it.
Ground that has long looked the same also shows how far the machine has sunk since the map began.
"""

import numpy as np

from hma.world.depth import (
    BASELINE_M,
    MATCH_WIDTH,
    MOUNT_POSITION_M,
    MOUNT_ROTATION_RAD,
    PATCH_NOISE,
    PIXEL_NOISE,
    SCALE,
    range_noise,
)
from hma.world.onboard import rays

CELL, HALF, LAYERS = 0.05, 10.0, 4
GAP, GATE_M = 0.12, (0.05, 0.15)
CONFIRM, MISSES = 3, 4
SPREAD_M, DRIFT_M2_S = 0.015, 0.02**2
TILT_RAD, REPEAT_M = 0.002, 0.015
TOUCH_M, UNKNOWN_CONTACT_M = 0.10, 0.3
PUSH_M, POUR_M = 0.3, 0.6
POUR, EMPTY = np.radians([120, 140])
ANCHOR_SIGHTINGS, ANCHOR_COLUMNS, ANCHOR_GATE_M = 16, 200, 0.05
UNKNOWN, CURRENT, DISTURBED = 0, 1, 2


def _kernels():
    """The compiled loops, loaded when the first map needs them."""
    from hma.world import mapping

    return mapping


class Memory:
    def __init__(self):
        n = round(2 * HALF / CELL)
        shape = (n * n, LAYERS)
        self._n = n
        self._centre = (np.stack(np.divmod(np.arange(n * n), n), axis=1) + 0.5) * CELL - HALF
        self._z = np.full(shape, np.nan)
        self._var, self._bias = np.zeros(shape), np.zeros(shape)
        self._seen, self._missed = np.zeros(shape, np.int32), np.zeros(shape, np.int32)
        self._time = np.full(shape, -np.inf)
        self._anchor = np.full(shape, np.nan)
        self._withdrawn = np.zeros(shape, bool)
        self._laden = self._poured = False
        self._scratch = None
        self.time_s = None
        self.lift_m = 0.0

    @property
    def _state(self):
        return (
            self._z, self._var, self._bias, self._seen,
            self._missed, self._time, self._anchor, self._withdrawn,
        )  # fmt: skip

    def touch(self, tool):
        """Withdraw surfaces the bucket may have moved, and those under a tipping bucket."""
        run, state = _kernels(), self._state
        column = np.empty(len(tool.points), np.int64)
        limits = TOUCH_M, UNKNOWN_CONTACT_M
        grid = HALF, CELL, self._n
        contact, inside = run.lowered(
            tool.points, self.lift_m, grid, limits, state, CONFIRM, column
        )
        if not inside:
            return
        if contact:
            self._laden, self._poured = True, False
            column, reach = column[:contact], PUSH_M
        elif self._laden and tool.pitch < POUR:
            self._poured = True
            column, reach = column[:inside], POUR_M
        else:
            if self._poured and tool.pitch > EMPTY:
                self._laden = self._poured = False
            return
        run.withdraw(column, round(reach / CELL), self._n, state)

    def _settle(self, column, z):
        """Median offset between ground that has not changed and its first settled height."""
        gap = np.empty(len(z))
        found = _kernels().settle(column, z, self._anchor, self.lift_m, ANCHOR_GATE_M, gap)
        if found >= ANCHOR_COLUMNS:
            self.lift_m = float(np.median(gap[:found]))

    def fuse(self, exposure):
        """Add one exposure and drop surfaces that several rays in a row passed through."""
        run, depth, pose = _kernels(), exposure.depth, exposure.pose
        focal, width = exposure.matrix[0, 0], depth.shape[1]
        size = depth.size
        if self._scratch is None or len(self._scratch[5]) < size:
            self._scratch = (
                np.zeros(self._n**2, np.int32), np.empty(self._n**2, np.int32),
                np.empty(size, np.int32), np.empty(size, np.int32),
                np.empty(size, np.int32), np.empty(size), np.empty((3, size)),
            )  # fmt: skip
            self._sight, self._turned = np.empty((2, size, 3))
        grid = rays(exposure.matrix, depth.shape)
        distance = np.empty(size)
        count = run.gather(
            depth, exposure.machine, grid[0, :, 0], grid[:, 0, 1], self._sight, distance
        )
        distance = distance[:count]
        sight = np.matmul(self._sight[:count], pose[:, :3].T, out=self._turned[:count])
        column, parts = np.empty(count, np.int32), np.empty((3, count))
        noise = np.hypot(PIXEL_NOISE, PATCH_NOISE)
        errors = (
            noise,
            focal * MATCH_WIDTH / width * BASELINE_M,
            np.hypot(MOUNT_ROTATION_RAD, TILT_RAD),
            SCALE,
            MOUNT_POSITION_M**2,
        )
        found = run.surfaces(
            sight, distance, pose[:, 3], (HALF, CELL, self._n, GAP), errors,
            self._scratch, column, parts,
        )  # fmt: skip
        column, parts = column[:found], parts[:, :found]
        matched = np.zeros_like(self._withdrawn)
        if found:
            self._settle(column, parts[0])
            parts[0] += self.lift_m
            parts[1] += SPREAD_M**2
            rules = *GATE_M, DRIFT_M2_S, CONFIRM, ANCHOR_SIGHTINGS
            run.merge(column, parts, exposure.time_s, rules, self._state, matched)
        pose = pose + self.lift_m * np.array([[0] * 4, [0] * 4, [0, 0, 0, 1]])
        gone = np.empty(self._z.size, np.int64)
        found = run.pierced(
            self._z, matched, HALF, CELL, self._n, depth, exposure.matrix, pose,
            1.5 * range_noise(1.0, focal, width), gone,
        )  # fmt: skip
        if found < 0:
            gone = self._pierced(exposure._replace(pose=pose), matched, focal, width)
        else:
            gone = gone[:found]
        run.drop(gone, MISSES, self._state)
        self.time_s = exposure.time_s

    def _pierced(self, exposure, matched, focal, width):
        """The slow, exact list of surfaces the camera sees through."""
        index = np.flatnonzero(np.isfinite(self._z) & ~matched)
        column, layer = np.divmod(index, LAYERS)
        points = np.column_stack([self._centre[column], self._z[column, layer]])
        points -= exposure.pose[:, 3]
        local = points @ exposure.pose[:, :3]
        ahead = local[:, 2] > 0.1
        local, index = local[ahead], index[ahead]
        pixel = local @ exposure.matrix.T
        pixel = np.floor(pixel[:, :2] / pixel[:, 2:]).astype(int)
        height, width_ = exposure.depth.shape
        inside = ((pixel >= 0) & (pixel < [width_, height])).all(axis=1)
        local, index, pixel = (a[inside] for a in (local, index, pixel))
        beyond = exposure.depth[pixel[:, 1], pixel[:, 0]] - local[:, 2]
        return index[beyond > np.maximum(0.05, 1.5 * range_noise(local[:, 2], focal, width))]

    def surfaces(self):
        """Every confirmed surface as x, y, z, standard deviation, last sighting and trust."""
        column, layer = np.nonzero(np.isfinite(self._z) & (self._seen >= CONFIRM))
        i = (column, layer)
        return {
            "points": np.column_stack([self._centre[column], self._z[i]]),
            "sigma": np.sqrt(self._var[i] + self._bias[i]),
            "seen_s": self._time[i],
            "current": ~self._withdrawn[i],
        }

    def stacked(self):
        """Columns that hold current confirmed surfaces at more than one height."""
        held = np.isfinite(self._z) & (self._seen >= CONFIRM) & ~self._withdrawn
        return int((held.sum(axis=1) > 1).sum())

    def _view(self, column, shape):
        state, view = np.empty(len(column), np.int64), np.empty((4, len(column)))
        _kernels().view(column, self._state, CONFIRM, state, view)
        height, variance, sigma, seen_s = view.reshape(4, *shape)
        return {
            "height": height,
            "variance": variance,
            "sigma": sigma,
            "seen_s": seen_s,
            "state": state.reshape(shape),
        }

    def sample(self, index):
        """What terrain() holds at these [ix, iy] cells, without reading the rest of the map."""
        axis = np.arange(self._n)
        column = axis[index[0]] * self._n + axis[index[1]]
        return self._view(column.ravel(), column.shape)

    def terrain(self):
        """Highest confirmed surface per column, indexed [ix, iy]. Unseen columns stay NaN.

        A disturbed column keeps its last height for reference and is no measurement of now.
        """
        return self._view(np.arange(len(self._z)), (self._n, self._n))


def change(before, after):
    """Height difference and its uncertainty where both views are current, otherwise NaN.

    A fixed calibration error cancels between visits. Tilt and settling do not.
    """
    both = (before["state"] == CURRENT) & (after["state"] == CURRENT)
    delta = np.where(both, after["height"] - before["height"], np.nan)
    axis = (np.arange(len(delta)) + 0.5) * CELL - HALF
    reach = np.hypot(axis[:, None], axis[None, :])
    sigma = np.sqrt(
        before["variance"] + after["variance"] + 2 * (reach * TILT_RAD) ** 2 + REPEAT_M**2
    )
    return delta, np.where(both, sigma, np.nan)
