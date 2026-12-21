"""Dry soil above repose diffuses downhill with an assumed 50 mm mobile layer.
Each pair exchanges loose mass in float32 height increments for a two-metre bed.
"""

import math

import numpy as np
import warp as wp

_REPOSE = math.tan(math.radians(30))
_DIFFUSIVITY = math.sqrt(9.81 * 0.05**3)
_UNITS = 2.0**23
_DIAGONAL = math.sqrt(2)


@wp.kernel
def _tick(clock: wp.array(dtype=int), period: int):
    w = wp.tid()
    clock[w] = (clock[w] + 1) % period


@wp.kernel
def _reset(clock: wp.array(dtype=int), mask: wp.array(dtype=wp.bool)):
    w = wp.tid()
    if mask[w]:
        clock[w] = 0


@wp.kernel
def _relax(
    clock: wp.array(dtype=int),
    height: wp.array3d(dtype=float),
    compaction: wp.array3d(dtype=float),
    surface: wp.array3d(dtype=float),
    rise: float,
    rate: float,
    stride: int,
):
    w, start, j = wp.tid()
    if clock[w] != 0:
        return
    n = height.shape[1]
    for i in range(start, n, stride):
        h = height[w, i, j]
        incoming = wp.int32(0)
        outgoing = wp.int32(0)
        for x in range(wp.max(0, i - 1), wp.min(i + 2, n)):
            for y in range(wp.max(0, j - 1), wp.min(j + 2, height.shape[2])):
                delta = height[w, x, y] - h
                diagonal = x != i and y != j
                excess = wp.abs(delta) - rise * (_DIAGONAL if diagonal else 1.0)
                if excess > 0.0:
                    amount = int(wp.round(excess * rate * (0.5 if diagonal else 1.0)))
                    if delta > 0.0:
                        incoming += amount
                    else:
                        outgoing += amount
        if outgoing > 0:
            c = compaction[w, i, j]
            released = wp.min(c, wp.round(float(outgoing) * c / (2.0 + h + c)) / _UNITS)
            compaction[w, i, j] = c - released
            h += released
        surface[w, i, j] = h + float(incoming - outgoing) / _UNITS


@wp.kernel
def _commit(
    clock: wp.array(dtype=int),
    height: wp.array3d(dtype=float),
    surface: wp.array3d(dtype=float),
    stride: int,
):
    w, start, j = wp.tid()
    if clock[w] == 0:
        for i in range(start, height.shape[1], stride):
            height[w, i, j] = surface[w, i, j]


class Avalanche:
    def __init__(self, count, dx, dt, device):
        self.device = wp.get_device(device)
        self.clock = wp.zeros(count, dtype=int, device=self.device)
        n = round(20 / dx)
        self.surface = wp.empty((count, n, n), dtype=float, device=self.device)
        hz = 32 if dx >= 0.1 else 64
        self.period = max(1, round(1 / (dt * hz)))
        self.rate = min(1 / 8, _DIFFUSIVITY * self.period * dt / (2 * dx**2)) * _UNITS
        self.rise = dx * _REPOSE
        self.stride = 16 if self.device.is_cuda else 1

    def apply(self, height, compaction):
        dim = (height.shape[0], self.stride, height.shape[2])
        wp.launch(_tick, self.clock.shape, [self.clock, self.period], device=self.device)
        wp.launch(
            _relax,
            dim,
            [self.clock, height, compaction, self.surface, self.rise, self.rate, self.stride],
            device=self.device,
        )
        wp.launch(_commit, dim, [self.clock, height, self.surface, self.stride], device=self.device)

    def reset(self, mask=None):
        if mask is None:
            self.clock.zero_()
            return
        if not isinstance(mask, np.ndarray) or mask.shape != self.clock.shape or mask.dtype != bool:
            raise ValueError("Expected one boolean per world")
        wp.launch(
            _reset,
            self.clock.shape,
            [self.clock, wp.array(mask, dtype=wp.bool, device=self.device)],
            device=self.device,
        )
