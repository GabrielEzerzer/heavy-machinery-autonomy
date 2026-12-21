"""Surface soil above repose diffuses downhill with an assumed 50 mm mobile layer.
Each pair exchanges loose mass in float32 height increments for a two-metre bed.
"""

import math

import numpy as np
import warp as wp

from hma.world.cutting import _TIP, _WIDTH
from hma.world.material import SAND

_SLIP_DEPTH = 0.5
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
def _steel(
    clock: wp.array(dtype=int),
    ceiling: wp.array3d(dtype=float),
    pose: wp.array2d(dtype=wp.transform),
    points: wp.array(dtype=wp.vec3),
    dx: float,
):
    w, lane = wp.tid()
    if clock[w] == 0:
        n = ceiling.shape[1]
        rows = int(wp.ceil(0.4 / dx))
        cols = int(wp.ceil(2.0 * _WIDTH / dx))
        for k in range(lane, points.shape[0] + (rows + 1) * (cols + 1), 256):
            point = wp.vec3()
            if k < points.shape[0]:
                point = points[k]
            else:
                index = k - points.shape[0]
                t = float(index // (cols + 1)) / float(rows)
                y = _WIDTH * (float(index % (cols + 1)) / float(cols) - 0.5)
                point = _TIP + wp.vec3(-0.134 * t, y, -0.124 * t)
            p = wp.transform_point(pose[w, 1], point)
            i = int(wp.floor(p[0] / dx + 0.5 * float(n)))
            j = int(wp.floor(p[1] / dx + 0.5 * float(n)))
            if i >= 0 and j >= 0 and i < n and j < n:
                wp.atomic_min(ceiling, w, i, j, p[2])


@wp.kernel
def _relax(
    clock: wp.array(dtype=int),
    height: wp.array3d(dtype=float),
    compaction: wp.array3d(dtype=float),
    surface: wp.array3d(dtype=wp.vec2),
    ceiling: wp.array3d(dtype=float),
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
        c = compaction[w, i, j]
        incoming = wp.int32(0)
        outgoing = wp.int32(0)
        for x in range(wp.max(0, i - 1), wp.min(i + 2, n)):
            for y in range(wp.max(0, j - 1), wp.min(j + 2, height.shape[2])):
                delta = height[w, x, y] - h
                diagonal = x != i and y != j
                excess = wp.abs(delta) - rise * (_DIAGONAL if diagonal else 1.0)
                if excess > 0.0:
                    if wp.min(ceiling[w, i, j], ceiling[w, x, y]) <= wp.max(h, height[w, x, y]):
                        continue
                    receiver = c if delta > 0.0 else compaction[w, x, y]
                    excess = wp.min(excess, wp.max(0.0, wp.abs(delta) - 0.5 * receiver))
                    amount = int(wp.round(excess * rate * (0.5 if diagonal else 1.0)))
                    if delta > 0.0:
                        incoming += amount
                    else:
                        outgoing += amount
        if outgoing > 0:
            released = wp.min(c, wp.round(float(outgoing) * c / (2.0 + h + c)) / _UNITS)
            c -= released
            h += released
        surface[w, i, j] = wp.vec2(h + float(incoming - outgoing) / _UNITS, c)


@wp.kernel
def _commit(
    clock: wp.array(dtype=int),
    height: wp.array3d(dtype=float),
    compaction: wp.array3d(dtype=float),
    surface: wp.array3d(dtype=wp.vec2),
    ceiling: wp.array3d(dtype=float),
    stride: int,
):
    w, start, j = wp.tid()
    if clock[w] == 0:
        for i in range(start, height.shape[1], stride):
            updated = surface[w, i, j]
            height[w, i, j] = updated[0]
            compaction[w, i, j] = updated[1]
            ceiling[w, i, j] = wp.inf


class Avalanche:
    def __init__(self, count, dx, dt, device, soil=SAND):
        self.device = wp.get_device(device)
        self.clock = wp.zeros(count, dtype=int, device=self.device)
        n = round(20 / dx)
        self.surface = wp.empty((count, n, n), dtype=wp.vec2, device=self.device)
        self.ceiling = wp.full((count, n, n), value=wp.inf, dtype=float, device=self.device)
        self.dx = dx
        hz = 32 if dx >= 0.1 else 64 if dx >= 0.05 else 256
        self.period = max(1, round(1 / (dt * hz)))
        self.rate = min(1 / 8, _DIFFUSIVITY * self.period * dt / (2 * dx**2)) * _UNITS
        self.rise = dx * (soil.friction + soil.cohesion / (soil.density * 9.81 * _SLIP_DEPTH))
        self.stride = 16 if self.device.is_cuda else 1

    def apply(self, height, compaction, pose=None, points=None):
        dim = (height.shape[0], self.stride, height.shape[2])
        wp.launch(_tick, self.clock.shape, [self.clock, self.period], device=self.device)
        if pose is not None:
            wp.launch(
                _steel,
                (height.shape[0], 256),
                [self.clock, self.ceiling, pose, points, self.dx],
                device=self.device,
            )
        wp.launch(
            _relax,
            dim,
            [
                self.clock,
                height,
                compaction,
                self.surface,
                self.ceiling,
                self.rise,
                self.rate,
                self.stride,
            ],
            device=self.device,
        )
        wp.launch(
            _commit,
            dim,
            [self.clock, height, compaction, self.surface, self.ceiling, self.stride],
            device=self.device,
        )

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
