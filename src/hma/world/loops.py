"""Compiled loops of the camera path, imported on first use so that runs without one skip numba.

Constants come in as arguments because numba's cache misses a change made in another file.
"""

import numpy as np
from numba import njit


@njit(cache=True, nogil=True, fastmath={"nnan", "nsz"})
def _highest(row):
    top = row[0]
    for h in row:
        top = max(top, h)
    return top


@njit(cache=True, nogil=True)
def store(height, low, high, out):
    """Write heights above the bed floor over their range, swapping axes. Zero if not finite."""
    n = len(height)
    top, finite = high, True
    for i in range(n):
        for h in height[i]:
            finite &= h - h == 0
        top = max(top, _highest(height[i]))
    if not finite:
        return 0.0
    size, row = top - low, np.empty(n, np.float32)
    for i in range(n):
        for j in range(n):
            row[j] = (max(np.float64(height[i, j]), low) - low) / size
        for j in range(n):
            out[j * n + i] = row[j]
    return size


@njit(cache=True, nogil=True, error_model="numpy")
def measure(z, focal, scale, pixel, patch, holes, gaps, limits, out):
    """Write what the camera reports of true ranges in metres, as millimetres.

    Pixels beside an occlusion edge, or on a surface seen at a shallow angle, give no return.
    """
    pixel_noise, pixel_loss, patch_loss, step, jump, near, far, side = limits
    rows, columns = z.shape
    coarse, seen = np.empty(columns), np.empty(columns)
    blank, edge = np.empty(columns, np.bool_), np.zeros(columns + 1, np.bool_)
    broken = np.zeros((rows + 1, columns), np.bool_)
    for i in range(rows - 1):
        for j in range(columns):
            a, b = z[i, j], z[i + 1, j]
            broken[i + 1, j] = np.abs(b - a) > jump * (a if a < b else b)
    for i in range(rows):
        if i % side == 0:
            for j in range(columns):
                coarse[j] = patch[i // side, j // side]
                blank[j] = gaps[i // side, j // side] < patch_loss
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
