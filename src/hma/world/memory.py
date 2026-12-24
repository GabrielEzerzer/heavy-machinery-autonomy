"""Persistent surfaces at several heights per 50 mm column, fused from posed depth.

A surface keeps its height, random variance, calibration allowance and last sighting. It goes when
the camera sees through it. Contact with the bucket withdraws it until a new view replaces it.
Ground that has long looked the same also shows how far the machine has sunk since the map began.
"""

import numpy as np

from hma.world.depth import MOUNT_POSITION_M, MOUNT_ROTATION_RAD, SCALE, range_noise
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


def _grow(mask, radius):
    """Dilate a column mask by a disc."""
    n = round(radius / CELL)
    out = np.zeros_like(mask)
    disc = np.arange(-n, n + 1)
    disc = np.argwhere(disc[:, None] ** 2 + disc**2 <= n * n) - n
    a, b = (np.argwhere(mask)[:, None] + disc).reshape(-1, 2).T
    ok = (a >= 0) & (b >= 0) & (a < mask.shape[0]) & (b < mask.shape[1])
    out[a[ok], b[ok]] = True
    return out


def _by_height(column, z):
    """The order of np.lexsort((z, column)), from one key that rounds z by under 1e-11 m."""
    if not len(z) or np.abs(z).max() > 63:
        return np.lexsort((z, column))
    key = (column << 45) | ((z + 64) * 2.0**38).astype(np.int64)
    order = np.argsort(key)
    key = key[order]
    same = key[1:] == key[:-1]
    tied = np.flatnonzero(np.r_[same, False] | np.r_[False, same])
    among = order[tied]
    order[tied] = among[np.lexsort((among, z[among], key[tied]))]
    return order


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
        self.time_s = None
        self.lift_m = 0.0

    def _columns(self, points):
        index = np.floor((points[:, :2] + HALF) / CELL).astype(int)
        inside = ((index >= 0) & (index < self._n)).all(axis=1)
        return index[:, 0] * self._n + index[:, 1], inside

    def touch(self, tool):
        """Withdraw surfaces the bucket may have moved, and those under a tipping bucket."""
        column, inside = self._columns(tool.points)
        if not inside.any():
            return
        height = self._top(column[inside])[1]
        low = tool.points[inside, 2] + self.lift_m
        contact = np.where(np.isnan(height), low < UNKNOWN_CONTACT_M, low < height + TOUCH_M)
        footprint = np.zeros(self._n * self._n, bool)
        if contact.any():
            self._laden, self._poured = True, False
            footprint[column[inside][contact]] = True
            reach = PUSH_M
        elif self._laden and tool.pitch < POUR:
            self._poured = True
            footprint[column[inside]] = True
            reach = POUR_M
        else:
            if self._poured and tool.pitch > EMPTY:
                self._laden = self._poured = False
            return
        area = np.flatnonzero(_grow(footprint.reshape(self._n, self._n), reach))
        self._withdrawn[area] |= np.isfinite(self._z[area])
        self._anchor[area] = np.nan

    def _settle(self, column, z):
        """Median offset between ground that has not changed and its first settled height."""
        gap = self._anchor[column] - z[:, None]
        gap[np.isnan(gap) | (np.abs(gap - self.lift_m) > ANCHOR_GATE_M)] = np.inf
        layer = np.abs(gap - self.lift_m).argmin(axis=1)
        gap = gap[np.arange(len(z)), layer]
        gap = gap[np.isfinite(gap)]
        if len(gap) >= ANCHOR_COLUMNS:
            self.lift_m = float(np.median(gap))

    def fuse(self, exposure):
        """Add one exposure and drop surfaces that several rays in a row passed through."""
        depth, pose = exposure.depth, exposure.pose
        usable = np.isfinite(depth) & ~exposure.machine
        directions = rays(exposure.matrix, depth.shape)[usable] @ pose[:, :3].T
        distance = depth[usable]
        points = directions * distance[:, None] + pose[:, 3]
        focal, width = exposure.matrix[0, 0], depth.shape[1]
        column, inside = self._columns(points)
        order = np.flatnonzero(inside)
        order = order[_by_height(column[order], points[order, 2])]
        column, z = column[order], points[order, 2]
        matched = np.zeros_like(self._withdrawn)
        if len(order):
            new = np.r_[True, (np.diff(column) != 0) | (np.diff(z) > GAP)]
            start = np.flatnonzero(new)
            count = np.diff(np.r_[start, len(z)])

            def mean(a):
                return np.add.reduceat(a, start) / count

            slope = np.abs(directions[order, 2])
            noise = mean((range_noise(distance[order], focal, width) * slope) ** 2)
            reach = np.hypot(*(points[order, :2] - pose[:2, 3]).T)
            bias = mean(
                (reach * np.hypot(MOUNT_ROTATION_RAD, TILT_RAD)) ** 2
                + (distance[order] * SCALE * slope) ** 2
                + MOUNT_POSITION_M**2
            )
            column, height = column[start], mean(z)
            self._settle(column, height)
            height += self.lift_m
            self._merge(column, height, noise + SPREAD_M**2, bias, exposure.time_s, matched)
        pose = pose + self.lift_m * np.array([[0] * 4, [0] * 4, [0, 0, 0, 1]])
        self._carve(exposure._replace(pose=pose), matched, focal, width)
        self.time_s = exposure.time_s

    def _merge(self, column, z, noise, bias, time_s, matched):
        kept = self._z[column]
        gap = np.abs(kept - z[:, None])
        gap[self._withdrawn[column] | np.isnan(kept)] = np.inf
        layer = gap.argmin(axis=1)
        nearest = gap[np.arange(len(z)), layer]
        gate = np.clip(3 * np.sqrt(self._var[column, layer] + noise), *GATE_M)
        fresh = np.flatnonzero(nearest >= gate)
        near = np.flatnonzero(~(nearest >= gate))
        near = near[np.unique(column[near] * LAYERS + layer[near], return_index=True)[1]]
        i = (column[near], layer[near])
        prior = self._var[i] + DRIFT_M2_S * (time_s - self._time[i])
        gain = prior / (prior + noise[near])
        self._z[i] += gain * (z[near] - self._z[i])
        self._var[i], self._bias[i] = (1 - gain) * prior, bias[near]
        self._seen[i] += 1
        self._missed[i], self._time[i], matched[i] = 0, time_s, True
        settled = (self._seen[i] == ANCHOR_SIGHTINGS) & np.isnan(self._anchor[i])
        self._anchor[i] = np.where(settled, self._z[i], self._anchor[i])

        column, z, noise, bias = column[fresh], z[fresh], noise[fresh], bias[fresh]
        held, place = np.unique(column, return_inverse=True)
        rank = self._time[held] - 1e3 * (self._seen[held] < CONFIRM) - 1e6 * self._withdrawn[held]
        rank = np.where(np.isnan(self._z[held]), -1e9, np.where(matched[held], np.inf, rank))
        left = np.arange(len(fresh))
        for _ in range(LAYERS):
            if not len(left):
                break
            lowest = np.r_[True, np.diff(column[left]) != 0]
            first, left = left[lowest], left[~lowest]
            slot = rank[place[first]].argmin(axis=1)
            open_ = np.isfinite(rank[place[first], slot])
            first, slot = first[open_], slot[open_]
            i = (column[first], slot)
            self._z[i], self._var[i], self._bias[i] = z[first], noise[first], bias[first]
            self._seen[i], self._missed[i], self._time[i] = 1, 0, time_s
            self._withdrawn[i], self._anchor[i] = False, np.nan
            matched[i], rank[place[first], slot] = True, np.inf

    def _carve(self, exposure, matched, focal, width):
        column, layer = np.divmod(np.flatnonzero(np.isfinite(self._z) & ~matched), LAYERS)
        if not len(column):
            return
        points = np.column_stack([self._centre[column], self._z[column, layer]])
        points -= exposure.pose[:, 3]
        local = points @ exposure.pose[:, :3]
        ahead = local[:, 2] > 0.1
        local, column, layer = local[ahead], column[ahead], layer[ahead]
        pixel = local @ exposure.matrix.T
        pixel = np.floor(pixel[:, :2] / pixel[:, 2:]).astype(int)
        height, width_ = exposure.depth.shape
        inside = ((pixel >= 0) & (pixel < [width_, height])).all(axis=1)
        local, column, layer, pixel = (a[inside] for a in (local, column, layer, pixel))
        beyond = exposure.depth[pixel[:, 1], pixel[:, 0]] - local[:, 2]
        through = beyond > np.maximum(0.05, 1.5 * range_noise(local[:, 2], focal, width))
        i = (column[through], layer[through])
        self._missed[i] += 1
        gone = self._missed[i] >= MISSES
        i = (i[0][gone], i[1][gone])
        self._z[i], self._anchor[i] = np.nan, np.nan
        self._seen[i], self._withdrawn[i] = 0, False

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

    def _top(self, column):
        """State, height and layer index of the highest confirmed surface in these columns."""
        z = self._z[column]
        confirmed = np.isfinite(z) & (self._seen[column] >= CONFIRM)
        current = confirmed & ~self._withdrawn[column]
        state = np.where(confirmed.any(axis=1), DISTURBED, UNKNOWN)
        state[current.any(axis=1)] = CURRENT
        usable = np.where((state == CURRENT)[:, None], current, confirmed)
        height = np.where(usable, z, -np.inf)
        layer = height.argmax(axis=1)
        height = height[np.arange(len(column)), layer]
        return state, np.where(state == UNKNOWN, np.nan, height), (column, layer)

    def sample(self, index):
        """What terrain() holds at these [ix, iy] cells, without reading the rest of the map."""
        axis = np.arange(self._n)
        column = axis[index[0]] * self._n + axis[index[1]]
        state, height, i = self._top(column.ravel())
        known = state != UNKNOWN

        def view(a):
            return np.where(known, a, np.nan).reshape(column.shape)

        return {
            "height": view(height),
            "variance": view(self._var[i]),
            "sigma": view(np.sqrt(self._var[i] + self._bias[i])),
            "seen_s": view(self._time[i]),
            "state": state.reshape(column.shape),
        }

    def terrain(self):
        """Highest confirmed surface per column, indexed [ix, iy]. Unseen columns stay NaN.

        A disturbed column keeps its last height for reference and is no measurement of now.
        """
        state, height, i = self._top(np.arange(len(self._z)))
        known = state != UNKNOWN

        def view(a):
            return np.where(known, a, np.nan).reshape(self._n, self._n)

        return {
            "height": view(height),
            "variance": view(self._var[i]),
            "sigma": view(np.sqrt(self._var[i] + self._bias[i])),
            "seen_s": view(self._time[i]),
            "state": state.reshape(self._n, self._n),
        }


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
