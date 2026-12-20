"""Swept ZX120 lip on a two-metre bed. Assumed cohesionless soil and quasi-static blade loads.
One thread owns each world's columns, material transfers and wrist wrench.
"""

import math

import numpy as np
import warp as wp

from hma.machine.kinematics import BUCKET_LENGTH
from hma.world.balance import PAYLOAD_CENTRE

_TIP = wp.vec3(0.0, 0.0, BUCKET_LENGTH)
_CENTRE = wp.vec3(*PAYLOAD_CENTRE)
_WIDTH = 0.85
_TOOTH = 0.13
_VOLUME = 0.45
_DENSITY = 1600.0
_CAPACITY = _VOLUME * _DENSITY
_G = 9.81
_MU = math.tan(math.radians(30))
_PASSIVE = 3.0
_RADIUS = (3 * _VOLUME / (math.pi * _MU)) ** (1 / 3)
_SIDE_RADIUS = _RADIUS * 0.5 ** (1 / 3)
_TIE = 2e-6


@wp.func
def _resistance(
    height: wp.array3d(dtype=float),
    w: int,
    dx: float,
    origin: wp.vec3,
    edge: wp.vec3,
    span: wp.vec3,
    twist: wp.spatial_vector,
):
    n = height.shape[1]
    samples = 17
    width = _WIDTH / float(samples)
    force = wp.vec3()
    torque = wp.vec3()
    for k in range(samples):
        point = edge + ((float(k) + 0.5) * width - 0.5 * _WIDTH) * span
        r = point - origin
        speed = wp.spatial_bottom(twist) + wp.cross(wp.spatial_top(twist), r)
        horizontal = wp.vec3(speed[0], speed[1], 0.0)
        direction = horizontal / wp.max(0.01, wp.length(horizontal))
        for sample in range(3):
            ahead = point + (_TOOTH * (float(sample) + 0.5) / 3.0) * direction
            i = int(wp.floor(ahead[0] / dx + 0.5 * float(n)))
            j = int(wp.floor(ahead[1] / dx + 0.5 * float(n)))
            if i < 0 or i >= n or j < 0 or j >= n:
                continue
            depth = wp.max(0.0, height[w, i, j] - point[2])
            pressure = _PASSIVE * _DENSITY * _G * depth / 3.0
            drag = -0.5 * depth * pressure * width * direction
            if speed[2] <= 0.0:
                drag[2] = 0.020 * width * pressure
            force += drag
            torque += wp.cross(r, drag)
    return wp.spatial_vector(torque, force)


@wp.func
def _sweep(
    height: wp.array3d(dtype=float),
    compaction: wp.array3d(dtype=float),
    w: int,
    dx: float,
    previous: wp.transform,
    edge: wp.vec3,
    span: wp.vec3,
    mouth: wp.vec3,
):
    old_edge = wp.transform_point(previous, _TIP)
    old_span = wp.transform_vector(previous, wp.vec3(0.0, 1.0, 0.0))
    n = height.shape[1]
    before = old_span * (0.5 * _WIDTH)
    after = span * (0.5 * _WIDTH)
    lo = wp.min(old_edge - wp.abs(before), edge - wp.abs(after))
    hi = wp.max(old_edge + wp.abs(before), edge + wp.abs(after))
    first = wp.max(wp.vec3(), lo / dx + wp.vec3(0.5 * float(n)))
    last = wp.min(wp.vec3(float(n)), hi / dx + wp.vec3(0.5 * float(n) + 1.0))
    removed = wp.float64(0.0)
    captured = wp.float64(0.0)
    for i in range(int(first[0]), int(last[0])):
        x = (float(i) + 0.5 - 0.5 * float(n)) * dx
        for j in range(int(first[1]), int(last[1])):
            y = (float(j) + 0.5 - 0.5 * float(n)) * dx
            point = wp.vec3(x, y, 0.0)
            a = wp.cross(point - old_edge, old_span)[2]
            b = wp.cross(point - edge, span)[2]
            if wp.abs(a) <= _TIE or (wp.abs(b) > _TIE and a * b > 0.0):
                continue
            t = 1.0 if wp.abs(b) <= _TIE else a / (a - b)
            centre = wp.lerp(old_edge, edge, t)
            across = wp.lerp(old_span, span, t)
            horizontal = wp.vec3(across[0], across[1], 0.0)
            offset = wp.dot(point - centre, horizontal) / wp.max(wp.length_sq(horizontal), 1e-8)
            if offset < -0.5 * _WIDTH - _TIE or offset >= 0.5 * _WIDTH - _TIE:
                continue
            floor = wp.max(-2.0, centre[2] + offset * across[2])
            top = height[w, i, j]
            if top <= floor:
                continue
            shortening = compaction[w, i, j]
            left = shortening * ((floor + 2.0) / (top + 2.0))
            height[w, i, j] = floor
            compaction[w, i, j] = left
            amount = wp.float64(top) - wp.float64(floor)
            amount += wp.float64(shortening) - wp.float64(left)
            removed += amount
            sweep = edge - old_edge + offset * (span - old_span)
            if wp.dot(sweep, mouth) > 0.0:
                captured += amount
    return removed, captured


@wp.func
def _deposit(
    height: wp.array3d(dtype=float),
    w: int,
    dx: float,
    point: wp.vec3,
    radius: float,
    amount: wp.float64,
):
    n = height.shape[1]
    x = wp.clamp(point[0] / dx + 0.5 * float(n - 1), 0.0, float(n - 1))
    y = wp.clamp(point[1] / dx + 0.5 * float(n - 1), 0.0, float(n - 1))
    r = wp.max(1.0, radius / dx)
    i0, i1 = wp.max(0, int(x - r)), wp.min(n, int(x + r) + 1)
    j0, j1 = wp.max(0, int(y - r)), wp.min(n, int(y + r) + 1)
    weight = wp.float64(0.0)
    for i in range(i0, i1):
        for j in range(j0, j1):
            distance = wp.length(wp.vec2(float(i) - x, float(j) - y))
            weight += wp.float64(wp.max(0.0, r - distance))
    scale = amount / weight
    for i in range(i0, i1):
        for j in range(j0, j1):
            distance = wp.length(wp.vec2(float(i) - x, float(j) - y))
            if distance < r:
                height[w, i, j] += float(scale * wp.float64(r - distance))


@wp.kernel
def _cut(
    height: wp.array3d(dtype=float),
    compaction: wp.array3d(dtype=float),
    pose: wp.array2d(dtype=wp.transform),
    velocity: wp.array2d(dtype=wp.spatial_vector),
    wrench: wp.array2d(dtype=wp.spatial_vector),
    inventory: wp.array2d(dtype=wp.float64),
    previous: wp.array(dtype=wp.transform),
    dx: float,
    dt: float,
    kg_per_m: wp.float64,
):
    w = wp.tid()
    bucket = pose[w, 1]
    edge = wp.transform_point(bucket, _TIP)
    span = wp.transform_vector(bucket, wp.vec3(0.0, 1.0, 0.0))
    mouth = wp.transform_vector(bucket, wp.vec3(1.0, 0.0, 0.0))
    origin = wp.transform_get_translation(bucket)
    contact = _resistance(height, w, dx, origin, edge, span, velocity[w, 1])
    cut = wp.float64(0.0)
    scoop = wp.float64(0.0)
    if wp.length_sq(wp.transform_get_rotation(previous[w])) > 0.0:
        cut, scoop = _sweep(height, compaction, w, dx, previous[w], edge, span, mouth)
    previous[w] = bucket

    centre = wp.transform_vector(bucket, _CENTRE)
    outlet = wp.transform_vector(bucket, _TIP - _CENTRE)
    down = -wp.normalize(outlet)[2]
    slide = _G * (down - _MU * wp.sqrt(wp.max(0.0, 1.0 - down * down)))
    carried = inventory[w, 1]
    dumped = wp.float64(0.0)
    if slide > 0.0:
        scoop = wp.float64(0.0)
        flow = _CAPACITY * wp.sqrt(0.5 * slide / wp.length(outlet))
        dumped = wp.min(carried, wp.float64(flow * dt))
    captured = wp.min(kg_per_m * scoop, wp.float64(_CAPACITY) - carried)
    spill = cut * kg_per_m - captured
    carried += captured - dumped
    if spill > wp.float64(0.0):
        side = (0.5 * _WIDTH + _SIDE_RADIUS) * span
        half = spill / (wp.float64(2.0) * kg_per_m)
        _deposit(height, w, dx, edge - side, _SIDE_RADIUS, half)
        _deposit(height, w, dx, edge + side, _SIDE_RADIUS, half)
    if dumped > wp.float64(0.0):
        _deposit(height, w, dx, edge, _RADIUS, dumped / kg_per_m)
    inventory[w, 0] += cut * kg_per_m
    inventory[w, 1] = carried
    inventory[w, 2] += spill
    inventory[w, 3] += dumped
    weight = wp.vec3(0.0, 0.0, -_G * float(carried))
    wrench[w, 1] = contact + wp.spatial_vector(wp.cross(centre, weight), weight)


@wp.kernel
def _reset(
    mask: wp.array(dtype=wp.bool),
    inventory: wp.array2d(dtype=wp.float64),
    previous: wp.array(dtype=wp.transform),
):
    w = wp.tid()
    if mask[w]:
        for i in range(4):
            inventory[w, i] = wp.float64(0.0)
        previous[w] = wp.transform(wp.vec3(), wp.quat(0.0, 0.0, 0.0, 0.0))


class Cutting:
    """Inventory in kg stores cumulative cut, live load, cumulative spill and cumulative dump."""

    def __init__(self, count, dx, dt, device):
        self.count = count
        self.dx = dx
        self.dt = dt
        self.device = wp.get_device(device)
        self.inventory = wp.zeros((count, 4), dtype=wp.float64, device=self.device)
        self._previous = wp.zeros(count, dtype=wp.transform, device=self.device)

    def apply(self, height, compaction, pose, velocity, wrench):
        wp.launch(
            _cut,
            dim=self.count,
            inputs=[
                height,
                compaction,
                pose,
                velocity,
                wrench,
                self.inventory,
                self._previous,
                self.dx,
                self.dt,
                wp.float64(_DENSITY * self.dx**2),
            ],
            device=self.device,
        )

    def reset(self, mask):
        if mask is None:
            self.inventory.zero_()
            self._previous.zero_()
            return
        if mask.shape != (self.count,) or mask.dtype != np.bool_:
            raise ValueError("Expected one boolean per world")
        wp.launch(
            _reset,
            dim=self.count,
            inputs=[
                wp.array(mask, dtype=wp.bool, device=self.device),
                self.inventory,
                self._previous,
            ],
            device=self.device,
        )
