"""Swept ZX120 lip on a two-metre bed. Each column stores stratified heights and their mean.
External rises add a layer across all samples. Settlement shortens each sample proportionally.
"""

import math

import numpy as np
import warp as wp

from hma.machine.kinematics import BUCKET_LENGTH
from hma.world import flight
from hma.world.balance import PAYLOAD_CENTRE
from hma.world.material import SAND

wp.set_module_options({"enable_backward": False})

_TIP = wp.vec3(0.0, 0.0, BUCKET_LENGTH)
_CENTRE = wp.vec3(*PAYLOAD_CENTRE)
_WIDTH = 0.85
_TOOTH = 0.13
_G = 9.81
_TIE = 2e-6
_SIDE = 4
_SAMPLES = _SIDE**2


@wp.struct
class _Soil:
    density: float
    passive_weight: float
    passive_cohesion: float
    yield_pressure: float
    hardening: float
    capacity: float
    friction: float
    hold_force: float


@wp.func
def _surface(local: float, mean: float, top: float):
    if top < mean:
        return top + (local - mean) * ((top + 2.0) / (mean + 2.0))
    return local + (top - mean)


@wp.func
def _entering(sweep: wp.vec3, span: wp.vec3, mouth: wp.vec3):
    forward = wp.cross(mouth, span)[2] * wp.cross(sweep, span)[2]
    return forward > 0.0 and wp.dot(sweep, mouth) > 0.0


@wp.func
def _sample(point: wp.vec3, dx: float, k: int):
    row = (k % _SIDE) * _SIDE + _SIDE - 1 - k // _SIDE
    scale = dx / float(_SAMPLES)
    mid = 0.5 * float(_SAMPLES - 1)
    return point + scale * wp.vec3(float(k) - mid, float(row) - mid, 0.0)


@wp.func
def _leading_sample(direction: wp.vec3):
    u = _SIDE - 1 if float(_SIDE) * direction[0] > direction[1] else 0
    v = _SIDE - 1 if float(_SIDE) * direction[1] > -direction[0] else 0
    return u * _SIDE + v


@wp.func
def _resistance(
    height: wp.array3d(dtype=float),
    compaction: wp.array3d(dtype=float),
    subcells: wp.array4d(dtype=float),
    soil: _Soil,
    error: wp.array(dtype=int),
    w: int,
    dx: float,
    origin: wp.vec3,
    edge: wp.vec3,
    span: wp.vec3,
    twist: wp.spatial_vector,
    previous: wp.transform,
    mouth: wp.vec3,
    load_z: float,
    room_per_second: float,
):
    n = height.shape[1]
    samples = 17
    width = _WIDTH / float(samples)
    horizontal = wp.vec3(span[1], -span[0], 0.0)
    normal = wp.normalize(horizontal)
    projected_width = width * wp.length(horizontal)
    old_edge = wp.transform_point(previous, _TIP)
    old_span = wp.transform_vector(previous, wp.vec3(0.0, 1.0, 0.0))
    lifting = wp.spatial_vector()
    flux = wp.float32(0.0)
    force = wp.vec3()
    torque = wp.vec3()
    for k in range(samples):
        offset = (float(k) + 0.5) * width - 0.5 * _WIDTH
        point = edge + offset * span
        r = point - origin
        speed = wp.spatial_bottom(twist) + wp.cross(wp.spatial_top(twist), r)
        across = wp.dot(speed, normal)
        direction = normal * wp.sign(across)
        sweep = edge - old_edge + offset * (span - old_span)
        filling = (
            room_per_second > 0.0
            and across * wp.dot(normal, mouth) > 0.0
            and _entering(sweep, span, mouth)
        )
        drag_axis = -normal * wp.clamp(across / 0.01, -1.0, 1.0)
        for sample in range(3):
            if sample == 0 and not filling:
                continue
            ahead = point + (_TOOTH * (float(sample) - 0.5) / 2.0) * direction
            if sample == 0:
                ahead = point - 0.5 * sweep
            x = int(wp.floor((ahead[0] / dx + 0.5 * float(n)) * float(_SIDE)))
            y = int(wp.floor((ahead[1] / dx + 0.5 * float(n)) * float(_SIDE)))
            if x < 0 or x >= n * _SIDE or y < 0 or y >= n * _SIDE:
                continue
            i, j = x // _SIDE, y // _SIDE
            top = height[w, i, j]
            shortening = compaction[w, i, j]
            if not wp.isfinite(top) or not wp.isfinite(shortening) or shortening < 0.0:
                error[w] = 1
                continue
            if top <= -2.0:
                continue
            index = (x % _SIDE) * _SIDE + y % _SIDE
            if sample == 0:
                index = _leading_sample(direction)
                centre = dx * wp.vec3(
                    float(i) + 0.5 - 0.5 * float(n), float(j) + 0.5 - 0.5 * float(n), 0.0
                )
                probe = _sample(centre, dx, index)
                lateral = wp.cross(probe - edge, normal)[2]
                if wp.abs(lateral) >= 0.5 * _WIDTH * wp.length(horizontal):
                    continue
                if wp.dot(probe - (point - sweep), direction) < _TIE:
                    continue
            surface = _surface(subcells[w, i, j, index], subcells[w, i, j, _SAMPLES], top)
            floor = wp.max(-2.0, point[2])
            depth = wp.max(0.0, surface - floor)
            strain = shortening / (top + 2.0)
            area = depth * projected_width
            if sample > 0:
                pressure = 0.5 * soil.passive_weight * (1.0 + strain) * depth
                pressure += soil.passive_cohesion
                pressure += strain * (soil.yield_pressure + 0.5 * soil.hardening * shortening)
                drag = 0.5 * area * pressure * drag_axis
                force += drag
                torque += wp.cross(r, drag)
            if filling:
                kg_per_m = soil.density * (1.0 + strain) * area
                lift = wp.max(0.0, load_z - 0.5 * (surface + floor))
                reaction = -kg_per_m * _G * lift * direction
                lifting += wp.spatial_vector(wp.cross(r, reaction), reaction)
                flux += kg_per_m * wp.abs(across)
                filling = False
    if flux > room_per_second:
        lifting *= room_per_second / flux
    return wp.spatial_vector(torque, force) + lifting


@wp.func
def _sweep(
    height: wp.array3d(dtype=float),
    compaction: wp.array3d(dtype=float),
    subcells: wp.array4d(dtype=float),
    error: wp.array(dtype=int),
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
            top = height[w, i, j]
            mean = subcells[w, i, j, _SAMPLES]
            shortening = compaction[w, i, j]
            if not wp.isfinite(top) or not wp.isfinite(shortening) or shortening < 0.0:
                error[w] = 1
                continue
            if top <= -2.0:
                continue
            point = wp.vec3(x, y, 0.0)
            a = wp.cross(point - old_edge, old_span)[2]
            b = wp.cross(point - edge, span)[2]
            if wp.min(a, b) > dx or wp.max(a, b) < -dx:
                continue
            depth = wp.float64(0.0)
            scoop = wp.float64(0.0)
            total = wp.float64(0.0)
            for k in range(subcells.shape[3] - 1):
                local = subcells[w, i, j, k]
                if top != mean:
                    local = _surface(local, mean, top)
                    subcells[w, i, j, k] = local
                total += wp.float64(local)
                if local <= lo[2]:
                    continue
                sample = _sample(point, dx, k)
                start = wp.cross(sample - old_edge, old_span)[2]
                end = wp.cross(sample - edge, span)[2]
                if (start > _TIE) == (end > _TIE):
                    continue
                t = wp.clamp(start / (start - end), 0.0, 1.0)
                centre = wp.lerp(old_edge, edge, t)
                across = wp.lerp(old_span, span, t)
                horizontal = wp.vec3(across[0], across[1], 0.0)
                norm = wp.max(wp.length_sq(horizontal), 1e-8)
                offset = wp.dot(sample - centre, horizontal) / norm
                if offset < -0.5 * _WIDTH - _TIE or offset >= 0.5 * _WIDTH - _TIE:
                    continue
                floor = wp.max(-2.0, centre[2] + offset * across[2])
                if local <= floor:
                    continue
                subcells[w, i, j, k] = floor
                delta = wp.float64(local) - wp.float64(floor)
                depth += delta
                sweep = edge - old_edge + offset * (span - old_span)
                if _entering(sweep, across, mouth):
                    scoop += delta
            subcells[w, i, j, _SAMPLES] = top
            if depth == wp.float64(0.0):
                continue
            level = wp.clamp(float((total - depth) / wp.float64(_SAMPLES)), -2.0, top)
            left = shortening * ((level + 2.0) / (top + 2.0))
            height[w, i, j] = level
            subcells[w, i, j, _SAMPLES] = level
            compaction[w, i, j] = left
            amount = wp.float64(top) - wp.float64(level)
            amount += wp.float64(shortening) - wp.float64(left)
            removed += amount
            captured += amount * (scoop / depth)
    return removed, captured


@wp.kernel
def _cut(
    height: wp.array3d(dtype=float),
    compaction: wp.array3d(dtype=float),
    subcells: wp.array4d(dtype=float),
    pose: wp.array2d(dtype=wp.transform),
    velocity: wp.array2d(dtype=wp.spatial_vector),
    wrench: wp.array2d(dtype=wp.spatial_vector),
    inventory: wp.array2d(dtype=wp.float64),
    previous: wp.array(dtype=wp.transform),
    dx: float,
    dt: float,
    kg_per_m: wp.float64,
    soil: _Soil,
    state: flight.Flight,
):
    w = wp.tid()
    state.launch[w] = flight.Launch()
    if state.error[w] != 0:
        return
    bucket = pose[w, 1]
    edge = wp.transform_point(bucket, _TIP)
    span = wp.transform_vector(bucket, wp.vec3(0.0, 1.0, 0.0))
    mouth = wp.transform_vector(bucket, wp.vec3(1.0, 0.0, 0.0))
    origin = wp.transform_get_translation(bucket)
    twist = velocity[w, 1]
    if not wp.isfinite(edge) or not wp.isfinite(twist) or not wp.isfinite(state.airborne[w]):
        state.error[w] = 1
        return
    centre = wp.transform_vector(bucket, _CENTRE)
    outlet = wp.transform_vector(bucket, _TIP - _CENTRE)
    opening = edge
    through_mouth = mouth[2] < wp.normalize(outlet)[2]
    if through_mouth:
        outlet = -_CENTRE[0] * mouth
        opening = origin + centre + outlet
    down = -wp.normalize(outlet)[2]
    carried = inventory[w, 1]
    slope = wp.sqrt(wp.max(0.0, 1.0 - down * down))
    slide = _G * (down - soil.friction * slope)
    if not through_mouth and soil.hold_force > 0.0:
        mass = wp.max(1.0e-6, float(carried))
        area_fraction = wp.pow(mass / soil.capacity, 2.0 / 3.0)
        slide -= slope * soil.hold_force * area_fraction / mass
    room = wp.float64(soil.capacity) - carried
    has_previous = wp.length_sq(wp.transform_get_rotation(previous[w])) > 0.0
    rate = float(room) / dt if has_previous and slide <= 0.0 else 0.0
    contact = _resistance(
        height,
        compaction,
        subcells,
        soil,
        state.error,
        w,
        dx,
        origin,
        edge,
        span,
        twist,
        previous[w],
        mouth,
        origin[2] + centre[2],
        rate,
    )
    cut = wp.float64(0.0)
    scoop = wp.float64(0.0)
    if has_previous:
        cut, scoop = _sweep(
            height, compaction, subcells, state.error, w, dx, previous[w], edge, span, mouth
        )
    previous[w] = bucket
    dumped = wp.float64(0.0)
    if slide > 0.0:
        scoop = wp.float64(0.0)
        omega = wp.spatial_top(twist)
        centre_speed = wp.spatial_bottom(twist) + wp.cross(omega, centre)
        change = wp.cross(omega, outlet)
        kinetic = wp.dot(centre_speed + 0.5 * change, change)
        slide = wp.max(0.0, slide + wp.min(0.0, kinetic) / wp.length(outlet))
        n = height.shape[1]
        for lane in range(3):
            point = opening + ((float(lane) - 1.0) * _WIDTH / 3.0) * span
            i = int(wp.floor(point[0] / dx + 0.5 * float(n)))
            j = int(wp.floor(point[1] / dx + 0.5 * float(n)))
            if 0 <= i and i < n and 0 <= j and j < n and point[2] < height[w, i, j]:
                slide = 0.0
        flow = soil.capacity * wp.sqrt(0.5 * slide / wp.length(outlet))
        dumped = wp.min(carried, wp.float64(flow * dt))
    captured = wp.min(kg_per_m * scoop, room)
    spill = cut * kg_per_m - captured
    carried += captured - dumped
    if spill > wp.float64(0.0):
        cutter = wp.transform_point(bucket, wp.vec3(-0.05, 0.0, 1.07))
        for lane in range(2):
            outward = (float(lane) * 2.0 - 1.0) * span
            point = cutter + 0.485 * outward
            speed = wp.spatial_bottom(twist) + wp.cross(wp.spatial_top(twist), point - origin)
            flight.emit(state, w, lane, point, speed, spill / wp.float64(2.0), outward)
    if dumped > wp.float64(0.0):
        exit_speed = wp.sqrt(2.0 * slide * wp.length(outlet))
        for lane in range(3):
            offset = (float(lane) - 1.0) * _WIDTH / 3.0
            point = opening + offset * span
            speed = wp.spatial_bottom(twist) + wp.cross(wp.spatial_top(twist), point - origin)
            speed += exit_speed * wp.normalize(outlet)
            flight.emit(state, w, lane + 2, point, speed, dumped / wp.float64(3.0), wp.vec3())
    if spill + dumped > wp.float64(0.0):
        state.cursor[w] = (state.cursor[w] + flight.STREAMS) % state.particles.shape[1]
    inventory[w, 0] += cut * kg_per_m
    inventory[w, 1] = carried
    inventory[w, 2] += spill
    inventory[w, 3] += dumped
    for i in range(4):
        if not wp.isfinite(inventory[w, i]) or inventory[w, i] < wp.float64(0.0):
            state.error[w] = 1
    weight = wp.vec3(0.0, 0.0, -_G * float(carried))
    wrench[w, 1] = contact + wp.spatial_vector(wp.cross(centre, weight), weight)


@wp.kernel
def _clear_subcells(mask: wp.array(dtype=wp.bool), subcells: wp.array4d(dtype=float)):
    w, i, j, k = wp.tid()
    if mask[w]:
        subcells[w, i, j, k] = 0.0


@wp.kernel
def _spill_work(
    state: flight.Flight,
    pose: wp.array2d(dtype=wp.transform),
    velocity: wp.array2d(dtype=wp.spatial_vector),
    wrench: wp.array2d(dtype=wp.spatial_vector),
    dt: float,
):
    w = wp.tid()
    cost = state.launch[w].spill_work
    if cost > wp.float64(0.0):
        arm = wp.transform_vector(pose[w, 1], _TIP)
        twist = velocity[w, 1]
        speed = wp.spatial_bottom(twist) + wp.cross(wp.spatial_top(twist), arm)
        if wp.length_sq(speed) > 0.0:
            force = (-float(cost) / (dt * wp.length_sq(speed))) * speed
            wrench[w, 1] += wp.spatial_vector(wp.cross(arm, force), force)
            state.required_work[w] -= cost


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

    def __init__(self, count, dx, dt, device, soil=SAND):
        if not math.isfinite(dt) or dt <= 0 or not math.isfinite(dx) or dx <= 0:
            raise ValueError("Expected positive finite cell size and time step")
        self.count = count
        self.dx = dx
        self.dt = dt
        self._kg_per_m = wp.float64(soil.density * dx**2)
        self._soil = _Soil()
        self._soil.density = soil.density
        self._soil.passive_weight = soil.passive * soil.density * _G
        self._soil.passive_cohesion = 2 * math.sqrt(soil.passive) * soil.cohesion
        self._soil.yield_pressure = soil.yield_pressure
        self._soil.hardening = soil.hardening
        self._soil.capacity = soil.capacity
        self._soil.friction = soil.friction
        length = math.dist(_TIP, _CENTRE)
        contact = _WIDTH * length
        section = 0.5 * (soil.capacity / soil.density) / length
        self._soil.hold_force = soil.adhesion * contact + soil.cohesion * section
        self.device = wp.get_device(device)
        self.inventory = wp.zeros((count, 4), dtype=wp.float64, device=self.device)
        self._previous = wp.zeros(count, dtype=wp.transform, device=self.device)
        n = round(20 / dx)
        self._subcells = wp.zeros((count, n, n, _SAMPLES + 1), dtype=float, device=self.device)

        self._flight = flight.allocate(count, dt, self.device)
        self.airborne = self._flight.airborne
        self.particles = self._flight.particles

    def apply(self, height, compaction, pose, velocity, wrench):
        n = height.shape[1]
        if height.shape != (self.count, n, n) or compaction.shape != height.shape:
            raise ValueError("Expected matching square soil grids per world")
        if n > self._subcells.shape[1]:
            raise ValueError("Soil grid exceeds the 20 m bed")
        wp.launch(
            _cut,
            dim=self.count,
            inputs=[
                height,
                compaction,
                self._subcells,
                pose,
                velocity,
                wrench,
                self.inventory,
                self._previous,
                self.dx,
                self.dt,
                self._kg_per_m,
                self._soil,
                self._flight,
            ],
            device=self.device,
        )

        args = [self._flight, height, wp.float64(self.dx)]
        packets = self.particles.shape[:2]
        wp.launch(flight.advance, packets, [*args, wp.float64(self.dt)], device=self.device)
        wp.launch(flight.land, self.count, [*args, self._kg_per_m], device=self.device)
        wp.launch(
            _spill_work,
            self.count,
            [self._flight, pose, velocity, wrench, self.dt],
            device=self.device,
        )
        if self.device.is_cpu:
            self.check()

    def check(self):
        """Check sticky packet faults at the host synchronization after CUDA graph replay."""
        errors = self._flight.error.numpy()
        if errors.any():
            reasons = ("", "invalid soil state", "soil packet overflow", "soil outside bed")
            w = int(np.argmax(errors))
            raise RuntimeError(f"World {w}: {reasons[errors[w]]}. Discard this run.")

    def reset(self, mask):
        if mask is None:
            mask = np.ones(self.count, dtype=bool)
        if mask.shape != (self.count,) or mask.dtype != np.bool_:
            raise ValueError("Expected one boolean per world")
        selected = wp.array(mask, dtype=wp.bool, device=self.device)
        wp.launch(
            _clear_subcells, self._subcells.shape, [selected, self._subcells], device=self.device
        )
        wp.launch(
            _reset, self.count, [selected, self.inventory, self._previous], device=self.device
        )
        packets = self.particles.shape[:2]
        wp.launch(flight.clear, packets, [selected, self._flight], device=self.device)
