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
from hma.world.onboard import Exposure, Tool, rays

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
    """The compiled loops, imported with the first map and not by code that wants a constant."""
    from hma.world import mapping

    return mapping


class Memory:
    def __init__(self):
        n = round(2 * HALF / CELL)
        self._n = n
        self._centre = (np.stack(np.divmod(np.arange(n * n), n), axis=1) + 0.5) * CELL - HALF
        self._cells = np.zeros((LAYERS, n * n), _kernels().SURFACE)
        self._cells["z"] = self._cells["anchor"] = np.nan
        self._cells["time"] = -np.inf
        self._held, self._matched = np.zeros((2, n * n), np.uint8)
        self._span = np.array([np.inf, -np.inf])
        self._laden = self._poured = False
        self._room = None
        self.lift_m = 0.0
        self._load()

    def _load(self):
        """Run every compiled loop on nothing, so that none has to load in the middle of a dig."""
        self.touch(Tool(0.0, np.full((1, 3), 2 * HALF), 0.0))
        _kernels().withdraw(np.empty(0, np.int64), 0, self._n, self._cells, self._held)
        nothing = np.full((2, 2), np.nan), np.zeros((2, 2), bool)
        self.fuse(Exposure(0.0, *nothing, np.eye(3), np.eye(3, 4)))
        self.sample((np.zeros(1, int), np.zeros(1, int)))
        self._room = self.time_s = None

    _z = property(lambda self: self._cells["z"].T)
    _var = property(lambda self: self._cells["var"].T)
    _bias = property(lambda self: self._cells["bias"].T)
    _time = property(lambda self: self._cells["time"].T)
    _seen = property(lambda self: self._cells["seen"].T)
    _missed = property(lambda self: self._cells["missed"].T)
    _anchor = property(lambda self: self._cells["anchor"].T)
    _withdrawn = property(lambda self: self._cells["withdrawn"].T)

    def _scratch(self, size):
        """Working arrays for one exposure of this many pixels, reused by the next."""
        if self._room is None or len(self._room[0]) < size:
            run, cells = _kernels(), self._n**2
            self._room = (
                np.empty(size, np.int32), np.empty((3, size)), np.empty(size, np.int32),
                np.full(cells, -1, np.int32), np.empty(cells + 1, np.int64),
                np.empty((5, max(size, self._n * LAYERS))), np.empty(size, run.PART),
                np.empty(cells * LAYERS, np.int64),
            )  # fmt: skip
        return self._room

    def touch(self, tool):
        """Withdraw surfaces the bucket may have moved, and those under a tipping bucket."""
        run, state = _kernels(), (self._cells, self._held)
        column = np.empty(len(tool.points), np.int64)
        limits = TOUCH_M, UNKNOWN_CONTACT_M
        plan = HALF, CELL, self._n, GAP
        contact, inside = run.lowered(
            tool.points, self.lift_m, plan, limits, *state, CONFIRM, column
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
        run.withdraw(column, round(reach / CELL), self._n, *state)

    def fuse(self, exposure):
        """Add one exposure and drop surfaces that several rays in a row passed through."""
        run, depth, pose = _kernels(), exposure.depth, exposure.pose
        focal, width = exposure.matrix[0, 0], depth.shape[1]
        plan = HALF, CELL, self._n, GAP
        column, values, after, head, touched, work, parts, gone = self._scratch(depth.size)
        column, values, grid = (
            column[: depth.size],
            values[:, : depth.size],
            rays(exposure.matrix, depth.shape),
        )
        errors = (
            np.hypot(PIXEL_NOISE, PATCH_NOISE),
            focal * MATCH_WIDTH / width * BASELINE_M,
            np.hypot(MOUNT_ROTATION_RAD, TILT_RAD),
            SCALE,
            MOUNT_POSITION_M**2,
        )
        run.locate(
            depth, exposure.machine, grid[0, :, 0], grid[:, 0, 1], pose, plan, errors,
            column, *values,
        )  # fmt: skip
        found = run.surfaces(column, *values, GAP, head, after, touched, work, parts)
        parts = parts[:found]
        self.lift_m = run.settle(
            parts, self._cells, self._held, self.lift_m, ANCHOR_GATE_M, ANCHOR_COLUMNS, work[0]
        )
        rules = *GATE_M, DRIFT_M2_S, CONFIRM, ANCHOR_SIGHTINGS
        run.merge(
            parts, self.lift_m, SPREAD_M**2, exposure.time_s, rules,
            self._cells, self._held, self._matched, self._span,
        )  # fmt: skip
        pose = pose + self.lift_m * np.array([[0] * 4, [0] * 4, [0, 0, 0, 1]])
        found = run.pierced(
            self._cells, self._held, self._matched, self._span, plan, depth,
            exposure.matrix, pose, 1.5 * range_noise(1.0, focal, width), work, gone,
        )  # fmt: skip
        gone = gone[:found]
        if found < 0:
            gone = self._pierced(exposure._replace(pose=pose), focal, width)
        run.drop(gone, MISSES, self._cells, self._held)
        self._matched[parts["column"]] = 0
        self.time_s = exposure.time_s

    def _pierced(self, exposure, focal, width):
        """The slow, exact list of surfaces the camera sees through."""
        matched = self._matched[:, None] >> np.arange(LAYERS) & 1
        index = np.flatnonzero(np.isfinite(self._z) & (matched == 0))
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
        seen_through = beyond > np.maximum(0.05, 1.5 * range_noise(local[:, 2], focal, width))
        column, layer = np.divmod(index[seen_through], LAYERS)
        return layer * self._n**2 + column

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
        size = int(np.prod(shape))
        state, view = np.empty(size, np.int64), np.empty((4, size))
        _kernels().view(column, self._cells, self._held, CONFIRM, state, *view)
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
        return self._view(np.empty(0, np.int64), (self._n, self._n))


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
