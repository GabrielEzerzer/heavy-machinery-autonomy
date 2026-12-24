"""Integrate bearing and drag on bucket steel and move yielding soil ahead or sideways.
The tool pays for any increase in gravitational energy in addition to dissipative drag.
"""

import mujoco as mj
import numpy as np
import warp as wp

from hma.machine.kinematics import BUCKET_LENGTH
from hma.world.balance import PAYLOAD_CENTRE
from hma.world.cutting import _TOOTH, _WIDTH
from hma.world.footprint import _DAMPING, _DEPTH
from hma.world.material import SAND

wp.set_module_options({"enable_backward": False})

_RUNOUT = 0.3
_MOBILIZED = 0.5
_YIELD_DEPTH = 0.025
_UNITS = 2.0**23
_FLUX = 2.0**36
_CENTRE = wp.vec3(*PAYLOAD_CENTRE)
_CHUNK = 256
_ROWS = 256
_POOL = 4096
_BLOCKS = 256


@wp.struct
class _Bed:
    stiffness: float
    weight: float
    friction: float
    adhesion: float
    cohesion: float
    elastic: float
    flow: wp.array3d(dtype=wp.vec2l)
    depth: wp.array3d(dtype=float)
    relief: wp.array3d(dtype=float)
    out: wp.array3d(dtype=int)
    gain: wp.array3d(dtype=int)
    resistance: wp.array2d(dtype=wp.spatial_vector)
    rise: wp.array2d(dtype=float)
    upper: wp.array(dtype=float)
    active: wp.array(dtype=int)
    moved: wp.array(dtype=int)
    has_stored: wp.array(dtype=int)
    next_stored: wp.array(dtype=int)
    cover: int
    top: wp.array3d(dtype=float)
    chunk_stored: wp.array2d(dtype=int)
    near: wp.array2d(dtype=int)
    chunks: wp.array2d(dtype=int)
    chunk_count: wp.array(dtype=int)


@wp.struct
class _Motion:
    bucket: wp.transform
    twist: wp.spatial_vector
    span: wp.vec3
    mouth: wp.vec3
    forward: wp.vec3
    across: wp.vec3
    lip: wp.vec3
    upper: float
    start: wp.vec2i
    width: float
    size: int


@wp.struct
class _Reaction:
    force: wp.spatial_vector
    relief: wp.spatial_vector
    sweep: wp.spatial_vector
    moved: int
    stored: int


@wp.struct
class _Spot:
    hit: bool
    r: wp.vec3
    speed: wp.vec3
    p: wp.vec3
    x: float
    y: float
    floor: float
    column: float


@wp.struct
class _Share:
    force: wp.spatial_vector
    relief: wp.spatial_vector
    sweep: wp.spatial_vector


@wp.struct
class _Work:
    motion: wp.array(dtype=_Motion)
    total: wp.array(dtype=int)
    chunks: wp.array(dtype=int)
    rows: wp.array(dtype=int)
    hits: wp.array3d(dtype=wp.uint32)
    count: wp.array2d(dtype=int)
    longest: wp.array(dtype=int)
    sample: wp.array3d(dtype=int)
    share: wp.array3d(dtype=_Share)


@wp.func
def _start(bucket: wp.transform, dx: float, n: int, side: int):
    p = wp.transform_get_translation(bucket)
    return wp.vec2i(
        int(wp.floor(p[0] / dx + 0.5 * float(n))) - side // 2,
        int(wp.floor(p[1] / dx + 0.5 * float(n))) - side // 2,
    )


@wp.func
def _box_min_z(pose: wp.transform, lo: wp.vec3, hi: wp.vec3):
    z = wp.float32(wp.inf)
    for k in range(8):
        pt = wp.vec3(
            lo[0] if (k & 1) == 0 else hi[0],
            lo[1] if (k & 2) == 0 else hi[1],
            lo[2] if (k & 4) == 0 else hi[2],
        )
        z = wp.min(z, wp.transform_point(pose, pt)[2])
    return z


def _triangles(
    model, parts=("shell", "runner", "cheek", "rim", "blade", "cutter", "adapter", "tooth")
):
    prefixes = tuple("bucket_" + part for part in parts)
    for i in np.flatnonzero(model.geom_bodyid == model.body("bucket").id):
        geom = model.geom(i)
        if not geom.name.startswith(prefixes):
            continue
        mesh = geom.dataid[0]
        start = model.mesh_vertadr[mesh]
        vertices = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
        rotation = np.empty(9)
        mj.mju_quat2Mat(rotation, geom.quat)
        points = vertices @ rotation.reshape(3, 3).T + geom.pos
        start = model.mesh_faceadr[mesh]
        yield points[model.mesh_face[start : start + model.mesh_facenum[mesh]]]


def _samples(model, spacing):
    """Lump strip areas onto nodes, integrating linear pressure exactly up to the apex."""
    faces = np.vstack(list(_triangles(model)))
    lengths = np.linalg.norm(np.roll(faces, -1, axis=1) - faces, axis=2)
    order = (lengths.argmin(axis=1)[:, None] + np.arange(3)) % 3
    a, b, c = np.take_along_axis(faces, order[:, :, None], axis=1).transpose(1, 0, 2)
    area = np.cross(b - a, c - a) * 0.5
    divisions = np.maximum(1, np.ceil(lengths / spacing).astype(int))
    u, v = divisions.min(axis=1), divisions.max(axis=1)
    count = (u + 1) * (v + 1)
    face = np.repeat(np.arange(len(count)), count)
    index = np.arange(len(face)) - np.repeat(count.cumsum() - count, count)
    i, j = np.divmod(index, v[face] + 1)
    s, t = i / u[face], j / v[face]
    base = a[face] + s[:, None] * (b - a)[face]
    points = base + t[:, None] * (c[face] - base)
    weight = np.where((s == 0) | (s == 1), 0.5, 1.0) / u[face]
    h = 1.0 / v[face]
    weight *= h * np.where(t == 0, 1 - h / 3, np.where(t == 1, h / 3, 2 * (1 - t)))
    return points, area[face] * weight[:, None]


@wp.kernel
def _prep_upper(bed: _Bed):
    w = wp.tid()
    bed.upper[w] = -_DEPTH
    bed.active[w] = 0
    bed.moved[w] = 0
    bed.next_stored[w] = 0


@wp.kernel
def _upper(
    height: wp.array3d(dtype=float),
    pose: wp.array2d(dtype=wp.transform),
    dx: float,
    bed: _Bed,
):
    w, lane = wp.tid()
    side = bed.flow.shape[1]
    n = height.shape[1]
    start = _start(pose[w, 1], dx, n, side)
    top = wp.float32(-_DEPTH)
    for k in range(lane, side * side, bed.rise.shape[1]):
        i, j = start[0] + k // side, start[1] + k % side
        if 0 <= i and i < n and 0 <= j and j < n:
            top = wp.max(top, height[w, i, j])
    wp.atomic_max(bed.upper, w, top)


@wp.kernel
def _classify(
    pose: wp.array2d(dtype=wp.transform),
    lo: wp.vec3,
    hi: wp.vec3,
    bed: _Bed,
):
    w = wp.tid()
    if _box_min_z(pose[w, 1], lo, hi) - 1.0e-5 < bed.upper[w]:
        bed.active[w] = 1
    elif bed.has_stored[w] != 0:
        bed.active[w] = 2


@wp.kernel
def _tops(
    height: wp.array3d(dtype=float), pose: wp.array2d(dtype=wp.transform), dx: float, bed: _Bed
):
    w, u, v = wp.tid()
    if bed.active[w] != 1:
        return
    n = height.shape[1]
    start = _start(pose[w, 1], dx, n, bed.flow.shape[1])
    i, j = start[0] + u, start[1] + v
    top = wp.float32(-_DEPTH)
    for r in range(wp.max(0, i - bed.cover), wp.min(n, i + bed.cover + 1)):
        for c in range(wp.max(0, j - bed.cover), wp.min(n, j + bed.cover + 1)):
            top = wp.max(top, height[w, r, c])
    bed.top[w, u, v] = top


@wp.kernel
def _near(
    pose: wp.array2d(dtype=wp.transform),
    lo: wp.array(dtype=wp.vec3),
    hi: wp.array(dtype=wp.vec3),
    bed: _Bed,
):
    w, c = wp.tid()
    active = bed.active[w]
    if active == 0:
        return
    low = active == 1 and _box_min_z(pose[w, 1], lo[c], hi[c]) - 1.0e-5 < bed.upper[w]
    bed.near[w, c] = 1 if low or bed.chunk_stored[w, c] != 0 else 0
    bed.chunk_stored[w, c] = 0


@wp.kernel
def _select(bed: _Bed):
    w = wp.tid()
    count = wp.int32(0)
    if bed.active[w] != 0:
        for c in range(bed.near.shape[1]):
            if bed.near[w, c] != 0:
                bed.chunks[w, count] = c
                count += 1
    bed.chunk_count[w] = count


@wp.func
def _patch(h: float, floor: float, stiffness: float, drag_limit: float):
    depth = wp.max(0.0, h - floor)
    return wp.vec4(
        depth,
        1.0 if h > floor else 0.0,
        wp.max(0.0, depth - _YIELD_DEPTH),
        wp.min(stiffness * depth, drag_limit),
    )


@wp.func
def _cover(cell: int, centre: float, width: float):
    return wp.clamp(0.5 * (1.0 + width) - wp.abs(float(cell) - centre), 0.0, 1.0)


@wp.func
def _locate(
    height: wp.array3d(dtype=float),
    bed: _Bed,
    m: _Motion,
    points: wp.array(dtype=wp.vec3),
    dx: float,
    dt: float,
    w: int,
    k: int,
):
    out = _Spot()
    bucket, twist, start = m.bucket, m.twist, m.start
    origin = wp.transform_get_translation(bucket)
    n, side = height.shape[1], bed.flow.shape[1]
    r = wp.transform_vector(bucket, points[k])
    if origin[2] + r[2] >= m.upper:
        return out
    speed = wp.spatial_bottom(twist) + wp.cross(wp.spatial_top(twist), r)
    motion = dt * wp.vec3(speed[0], speed[1], 0.0)
    p = origin + r + motion * (dx / wp.max(dx, wp.length(motion)))
    x = p[0] / dx + 0.5 * float(n - 1)
    y = p[1] / dx + 0.5 * float(n - 1)
    if x < -0.5 or x >= float(n) - 0.5 or y < -0.5 or y >= float(n) - 0.5:
        return out
    x = wp.clamp(x, 0.0, float(n - 1))
    y = wp.clamp(y, 0.0, float(n - 1))
    i, j = int(x + 0.5), int(y + 0.5)
    floor = wp.max(-_DEPTH, p[2])
    u, v = i - start[0], j - start[1]
    if 0 <= u and u < side and 0 <= v and v < side and floor >= bed.top[w, u, v]:
        return out
    column = height[w, i, j]
    if column <= -_DEPTH:
        return out
    out.hit = True
    out.r = r
    out.speed = speed
    out.p = p
    out.x = x
    out.y = y
    out.floor = floor
    out.column = column
    return out


@wp.func
def _react(
    height: wp.array3d(dtype=float),
    bed: _Bed,
    m: _Motion,
    points: wp.array(dtype=wp.vec3),
    areas: wp.array(dtype=wp.vec3),
    dx: float,
    dt: float,
    stored: wp.array2d(dtype=float),
    w: int,
    k: int,
):
    out = _Reaction()
    energy = wp.float32(stored[w, k])
    if energy != 0.0:
        stored[w, k] = 0.0
    spot = _locate(height, bed, m, points, dx, dt, w, k)
    if not spot.hit:
        return out
    bucket, start = m.bucket, m.start
    origin = wp.transform_get_translation(bucket)
    n = height.shape[1]
    r, speed, p = spot.r, spot.speed, spot.p
    x, y, floor, column = spot.x, spot.y, spot.floor, spot.column
    left = int(wp.floor(x - 0.5 * (m.width - 1.0)))
    back = int(wp.floor(y - 0.5 * (m.width - 1.0)))
    horizontal = wp.vec3(speed[0], speed[1], 0.0)
    tooth = points[k][2] >= BUCKET_LENGTH - _TOOTH
    drawing = wp.dot(horizontal, m.forward) * wp.dot(m.mouth, m.forward) > 0.0
    push = horizontal
    if tooth or (drawing and p[2] >= m.lip[2] + points[k][1] * m.span[2]):
        push = wp.dot(horizontal, m.across) * m.across
    sliding = push if tooth and drawing else horizontal
    drag_limit = _DAMPING * wp.length(sliding)
    patch = wp.vec4()
    low = column
    for dc in range(m.size):
        col = back + dc
        wy = _cover(col, y, m.width)
        if wy <= 0.0 or col < 0 or col >= n:
            continue
        for dr in range(m.size):
            row = left + dr
            wx = _cover(row, x, m.width)
            if wx <= 0.0 or row < 0 or row >= n:
                continue
            z = height[w, row, col]
            low = wp.min(low, z)
            patch += (wx * wy) * _patch(z, floor, bed.stiffness, drag_limit)
    patch = patch / (m.width * m.width)
    if patch[1] <= 0.0:
        return out
    depth = patch[0] / patch[1]
    steel = wp.transform_vector(bucket, areas[k])
    area = steel * patch[1]
    down = wp.max(0.0, -area[2])
    dz = dt * speed[2]
    remaining = wp.max(0.0, depth - dz)
    load = down * wp.max(0.0, bed.stiffness * remaining - _DAMPING * speed[2])
    rebound = wp.min(remaining, bed.elastic)
    if dz > 0.0:
        load = wp.min(load, wp.min(energy / dz, down * bed.stiffness * rebound))
    capacity = 0.5 * bed.stiffness * down * rebound * rebound
    work = wp.min(load, down * bed.stiffness * remaining) * dz
    new_stored = wp.clamp(energy - work, 0.0, capacity)
    if new_stored != 0.0:
        stored[w, k] = new_stored
        bed.chunk_stored[w, k // _CHUNK] = 1
        out.stored = 1
    breakout = wp.max(0.0, area[2]) * bed.cohesion
    breakout += down * bed.adhesion
    load_up = load - breakout * wp.clamp(speed[2] / 0.05, 0.0, 1.0)
    if dz >= 0.0:
        load_up -= wp.max(0.0, area[2]) * bed.weight * depth
    shear = (bed.friction * load / wp.max(0.05, wp.length(horizontal))) * horizontal
    sweep = wp.dot(area, push)
    outer = wp.dot(areas[k], points[k] - _CENTRE) > 0.0
    behind = wp.dot(m.lip - (origin + r), m.forward) * wp.sign(wp.dot(m.mouth, m.forward))
    wall = behind > _TOOTH and low <= floor + _YIELD_DEPTH
    scrape = horizontal if wall else push
    relief = not tooth and patch[0] > _YIELD_DEPTH and wp.length(scrape) > 0.0
    if outer and (relief or sweep > 0.0):
        out.moved = 1
        rate = 4.0 * dt * wp.length(scrape) / (m.width * dx)
        if relief and patch[2] > 0.0:
            rate = wp.min(rate, (patch[0] - _YIELD_DEPTH) / patch[2])
        travel = wp.normalize(push)
        volume = sweep * dt / (m.width * m.width * patch[1])
        flux = travel * (volume / (dx * dx) * _FLUX)
        for dc in range(m.size):
            col = back + dc
            wy = _cover(col, y, m.width)
            if wy <= 0.0 or col < 0 or col >= n:
                continue
            v = col - start[1]
            for dr in range(m.size):
                row = left + dr
                wx = _cover(row, x, m.width)
                if wx <= 0.0 or row < 0 or row >= n:
                    continue
                contact = height[w, row, col] - floor
                if contact <= 0.0:
                    continue
                weight = wx * wy
                u = row - start[0]
                if relief and contact > _YIELD_DEPTH:
                    exposure = wp.min(1.0, weight * contact / _YIELD_DEPTH)
                    fraction = wp.min(1.0, rate * exposure)
                    amount = fraction * (contact - _YIELD_DEPTH)
                    if amount > bed.relief[w, u, v]:
                        wp.atomic_max(bed.relief, w, u, v, amount)
                if sweep > 0.0:
                    moved = flux * weight
                    cell = wp.vec2l(wp.int64(wp.round(moved[0])), wp.int64(wp.round(moved[1])))
                    if cell[0] != wp.int64(0) or cell[1] != wp.int64(0):
                        wp.atomic_add(bed.flow, w, u, v, cell)
                    if contact > bed.depth[w, u, v]:
                        wp.atomic_max(bed.depth, w, u, v, contact)
        if relief:
            face = (wp.length(area) / wp.max(0.01, wp.length(scrape))) * scrape
            out.relief = wp.spatial_vector(wp.cross(r, face), face)
        if sweep > 0.0:
            face = (sweep / wp.max(0.01, wp.length(push))) * travel
            out.sweep = wp.spatial_vector(wp.cross(r, face), face)
    direction = sliding / wp.max(0.01, wp.length(sliding))
    drag = patch[3] * wp.max(0.0, wp.dot(steel, direction))
    force = wp.vec3(0.0, 0.0, load_up) - drag * direction - shear
    out.force = wp.spatial_vector(wp.cross(r, force), force)
    return out


@wp.func
def _motion(
    pose: wp.array2d(dtype=wp.transform),
    velocity: wp.array2d(dtype=wp.spatial_vector),
    bed: _Bed,
    dx: float,
    n: int,
    w: int,
):
    m = _Motion()
    m.bucket = pose[w, 1]
    m.twist = velocity[w, 1]
    m.upper = bed.upper[w]
    m.mouth = wp.transform_vector(m.bucket, wp.vec3(1.0, 0.0, 0.0))
    m.span = wp.transform_vector(m.bucket, wp.vec3(0.0, 1.0, 0.0))
    m.forward = wp.normalize(wp.vec3(m.span[1], -m.span[0], 0.0))
    m.across = wp.vec3(-m.forward[1], m.forward[0], 0.0)
    m.lip = wp.transform_point(m.bucket, wp.vec3(0.0, 0.0, BUCKET_LENGTH))
    m.start = _start(m.bucket, dx, n, bed.flow.shape[1])
    m.width = wp.max(1.0, 2.0 * _YIELD_DEPTH / dx)
    m.size = int(wp.ceil(m.width)) + 1
    return m


@wp.kernel
def _contact(
    height: wp.array3d(dtype=float),
    bed: _Bed,
    pose: wp.array2d(dtype=wp.transform),
    velocity: wp.array2d(dtype=wp.spatial_vector),
    points: wp.array(dtype=wp.vec3),
    areas: wp.array(dtype=wp.vec3),
    dx: float,
    dt: float,
    stored: wp.array2d(dtype=float),
    partial: wp.array2d(dtype=wp.spatial_vector),
    lanes: int,
):
    w, first = wp.tid()
    active = bed.active[w]
    if active == 0:
        return
    for lane in range(first, first + lanes):
        partial[w, lane] = wp.spatial_vector()
        bed.resistance[w, lane] = wp.spatial_vector()
    m = _motion(pose, velocity, bed, dx, height.shape[1], w)
    moved = wp.int32(0)
    kept = wp.int32(0)
    total = wp.spatial_vector()
    resistance = wp.spatial_vector()
    for c in range(bed.chunk_count[w]):
        base = bed.chunks[w, c] * _CHUNK
        for lane in range(first, wp.min(first + lanes, points.shape[0] - base)):
            if active == 2:
                stored[w, base + lane] = 0.0
                continue
            out = _react(height, bed, m, points, areas, dx, dt, stored, w, base + lane)
            moved |= out.moved
            kept |= out.stored
            if lanes == 1:
                total += out.force
                resistance += out.relief
                resistance += out.sweep
            else:
                partial[w, lane] += out.force
                if out.moved != 0:
                    bed.resistance[w, lane] += out.relief
                    bed.resistance[w, lane] += out.sweep
    if moved != 0:
        bed.moved[w] = 1
    if kept != 0:
        bed.next_stored[w] = 1
    if lanes == 1:
        partial[w, first] = total
        bed.resistance[w, first] = resistance


@wp.kernel
def _aim(
    height: wp.array3d(dtype=float),
    pose: wp.array2d(dtype=wp.transform),
    velocity: wp.array2d(dtype=wp.spatial_vector),
    dx: float,
    bed: _Bed,
    work: _Work,
):
    w = wp.tid()
    work.motion[w] = _motion(pose, velocity, bed, dx, height.shape[1], w)
    work.longest[w] = 0


@wp.kernel
def _queue(
    limit: wp.array(dtype=int),
    width: int,
    first: int,
    total: wp.array(dtype=int),
    slot: int,
    queue: wp.array(dtype=int),
):
    w, i = wp.tid()
    if first + i < limit[w]:
        queue[wp.atomic_add(total, slot, 1)] = w * width + first + i


@wp.kernel
def _screen(
    height: wp.array3d(dtype=float),
    bed: _Bed,
    points: wp.array(dtype=wp.vec3),
    dx: float,
    dt: float,
    stored: wp.array2d(dtype=float),
    work: _Work,
    blocks: int,
):
    block, lane = wp.tid()
    width = bed.chunks.shape[1]
    for item in range(block, work.total[0], blocks):
        w, slot = work.chunks[item] // width, work.chunks[item] % width
        k = bed.chunks[w, slot] * _CHUNK + lane
        if k >= points.shape[0]:
            continue
        if bed.active[w] == 1:
            spot = _locate(height, bed, work.motion[w], points, dx, dt, w, k)
            if spot.hit:
                wp.atomic_or(work.hits, w, lane, slot // 32, wp.uint32(1) << wp.uint32(slot % 32))
                continue
        if stored[w, k] != 0.0:
            stored[w, k] = 0.0


@wp.func
def _lowest(bits: wp.uint32):
    return int(wp.bit_count((bits & (~bits + wp.uint32(1))) - wp.uint32(1)))


@wp.kernel
def _rank(bed: _Bed, work: _Work):
    w, lane = wp.tid()
    count = wp.int32(0)
    if bed.active[w] == 1:
        for word in range((bed.chunk_count[w] + 31) // 32):
            bits = wp.uint32(work.hits[w, lane, word])
            if bits == wp.uint32(0):
                continue
            while bits != wp.uint32(0):
                slot = 32 * word + _lowest(bits)
                work.sample[w, count, lane] = bed.chunks[w, slot] * _CHUNK + lane
                bits = bits & (bits - wp.uint32(1))
                count += 1
            work.hits[w, lane, word] = wp.uint32(0)
        wp.atomic_max(work.longest, w, count)
    work.count[w, lane] = count


@wp.kernel
def _spread(
    height: wp.array3d(dtype=float),
    bed: _Bed,
    points: wp.array(dtype=wp.vec3),
    areas: wp.array(dtype=wp.vec3),
    dx: float,
    dt: float,
    stored: wp.array2d(dtype=float),
    work: _Work,
    slot: int,
    first: int,
    blocks: int,
):
    block, lane = wp.tid()
    width = work.sample.shape[1]
    for item in range(block, work.total[slot], blocks):
        w, row = work.rows[item] // width, work.rows[item] % width
        if row >= work.count[w, lane]:
            continue
        k = work.sample[w, row, lane]
        out = _react(height, bed, work.motion[w], points, areas, dx, dt, stored, w, k)
        share = _Share()
        share.force = out.force
        share.relief = out.relief
        share.sweep = out.sweep
        work.share[w, row - first, lane] = share
        if out.moved != 0:
            bed.moved[w] = 1
        if out.stored != 0:
            bed.next_stored[w] = 1


@wp.kernel
def _gather(bed: _Bed, work: _Work, first: int, partial: wp.array2d(dtype=wp.spatial_vector)):
    w, lane = wp.tid()
    if bed.active[w] != 1:
        return
    count = work.count[w, lane]
    if first > 0 and count <= first:
        return
    total = wp.spatial_vector()
    resistance = wp.spatial_vector()
    if first > 0:
        total = partial[w, lane]
        resistance = bed.resistance[w, lane]
    for row in range(wp.min(count - first, work.share.shape[1])):
        share = work.share[w, row, lane]
        total += share.force
        resistance += share.relief
        resistance += share.sweep
    partial[w, lane] = total
    bed.resistance[w, lane] = resistance


@wp.kernel
def _push(
    height: wp.array3d(dtype=float),
    compaction: wp.array3d(dtype=float),
    pose: wp.array2d(dtype=wp.transform),
    dx: float,
    bed: _Bed,
):
    w, u, v = wp.tid()
    if bed.moved[w] == 0:
        return
    flow = bed.flow[w, u, v]
    move = wp.vec2(float(flow[0]), float(flow[1])) / _FLUX
    bed.out[w, u, v] = 0
    relief = bed.relief[w, u, v]
    if wp.length_sq(move) == 0.0 and relief == 0.0:
        return
    n = height.shape[1]
    start = _start(pose[w, 1], dx, n, bed.flow.shape[1])
    i, j = start[0] + u, start[1] + v
    h, c = height[w, i, j], compaction[w, i, j]
    depth = wp.min(_MOBILIZED * wp.length(move), bed.depth[w, u, v])
    offset = wp.normalize(move) * (_RUNOUT / dx)
    if relief > depth:
        depth = relief
        bucket = pose[w, 1]
        centre = wp.transform_get_translation(bucket)
        span = wp.transform_vector(bucket, wp.vec3(0.0, 1.0, 0.0))
        side = wp.normalize(wp.vec2(span[0], span[1]))
        mid = 0.5 * float(n - 1)
        r = wp.vec2((float(i) - mid) * dx - centre[0], (float(j) - mid) * dx - centre[1])
        lateral = wp.dot(side, r)
        runout = _RUNOUT + 0.5 * wp.max(0.0, 0.5 * _WIDTH - wp.abs(lateral))
        offset = side * (runout / dx if lateral >= 0.0 else -runout / dx)
    units = int(wp.floor(depth * (1.0 + c / (_DEPTH + h)) * _UNITS))
    a, b = int(wp.floor(offset[0])), int(wp.floor(offset[1]))
    x, y = offset[0] - float(a), offset[1] - float(b)
    sent = wp.int32(0)
    for k in range(4):
        di, dj = a + k % 2, b + k // 2
        if i + di < 0 or i + di >= n or j + dj < 0 or j + dj >= n:
            continue
        weight = (x if k % 2 == 1 else 1.0 - x) * (y if k >= 2 else 1.0 - y)
        amount = wp.min(units - sent, int(wp.round(weight * float(units))))
        if amount > 0:
            wp.atomic_add(bed.gain, w, u + di, v + dj, amount)
            sent += amount
    bed.out[w, u, v] = sent


@wp.kernel
def _commit(
    height: wp.array3d(dtype=float),
    compaction: wp.array3d(dtype=float),
    pose: wp.array2d(dtype=wp.transform),
    dx: float,
    bed: _Bed,
):
    w, lane = wp.tid()
    if bed.moved[w] == 0:
        return
    side = bed.flow.shape[1]
    start = _start(pose[w, 1], dx, height.shape[1], side)
    rise = wp.float32(0.0)
    for k in range(lane, side * side, bed.rise.shape[1]):
        u, v = k // side, k % side
        gain = wp.int32(bed.gain[w, u, v])
        loss = wp.int32(bed.out[w, u, v])
        bed.flow[w, u, v] = wp.vec2l(wp.int64(0), wp.int64(0))
        bed.depth[w, u, v] = 0.0
        bed.relief[w, u, v] = 0.0
        bed.gain[w, u, v] = 0
        bed.out[w, u, v] = 0
        if gain == 0 and loss == 0:
            continue
        i, j = start[0] + u, start[1] + v
        h, c = height[w, i, j], compaction[w, i, j]
        released = 0.0
        if loss > 0:
            released = wp.min(c, wp.round(float(loss) * c / (_DEPTH + h + c)) / _UNITS)
        dm = float(gain - loss) / _UNITS
        dh = dm + released
        rise += 0.5 * (dm * (2.0 * h + dm) + released * (_DEPTH + h + dm) + dh * c)
        height[w, i, j] = wp.max(-_DEPTH, h + dh)
        compaction[w, i, j] = c - released
    bed.rise[w, lane] = bed.weight * dx * dx * rise


@wp.kernel
def _sum(
    partial: wp.array2d(dtype=wp.spatial_vector),
    wrench: wp.array2d(dtype=wp.spatial_vector),
    velocity: wp.array2d(dtype=wp.spatial_vector),
    dt: float,
    bed: _Bed,
):
    w = wp.tid()
    bed.has_stored[w] = bed.next_stored[w]
    if bed.active[w] != 1:
        return
    total = wp.spatial_vector()
    resistance = wp.spatial_vector()
    rise = wp.float32(0.0)
    moved = bed.moved[w] != 0
    for lane in range(partial.shape[1]):
        total += partial[w, lane]
        if moved:
            resistance += bed.resistance[w, lane]
            rise += bed.rise[w, lane]
    if moved:
        volume = dt * wp.dot(resistance, velocity[w, 1])
        if rise > 0.0 and volume > 0.0:
            total -= (rise / volume) * resistance
    wrench[w, 1] += total


@wp.kernel
def _reset(
    mask: wp.array(dtype=wp.bool),
    stored: wp.array2d(dtype=float),
    has_stored: wp.array(dtype=int),
    chunk_stored: wp.array2d(dtype=int),
):
    w, c = wp.tid()
    count = wp.int32(0)
    for k in range(c * _CHUNK, wp.min((c + 1) * _CHUNK, stored.shape[1])):
        if mask[w]:
            stored[w, k] = 0.0
        elif stored[w, k] != 0.0:
            count += 1
    chunk_stored[w, c] = 1 if count != 0 else 0
    if count != 0:
        wp.atomic_max(has_stored, w, 1)


class Shell:
    def __init__(self, model, count, dx, dt, device, soil=SAND, parallel=None, rows=None):
        points, areas = _samples(model, min(dx / 2, _YIELD_DEPTH / 3))
        self.points = wp.array(points, dtype=wp.vec3, device=device)
        self.areas = wp.array(areas, dtype=wp.vec3, device=device)
        self.partial = wp.empty((count, _CHUNK), dtype=wp.spatial_vector, device=device)
        self.stored = wp.zeros((count, len(points)), dtype=float, device=device)
        cuts = np.arange(0, len(points), _CHUNK)
        lo, hi = np.minimum.reduceat(points, cuts), np.maximum.reduceat(points, cuts)
        lo[0], hi[0] = np.minimum(lo[0], 0.0), np.maximum(hi[0], 0.0)
        self._boxes = [wp.array(a, dtype=wp.vec3, device=device) for a in (lo, hi)]
        self._lo, self._hi = wp.vec3(*lo.min(axis=0)), wp.vec3(*hi.max(axis=0))
        self.dx, self.dt = dx, dt
        reach = np.linalg.norm(points, axis=1).max() + _RUNOUT + 0.25 * _WIDTH + _YIELD_DEPTH
        side = 2 * int(np.ceil(reach / dx)) + 5
        shape = count, side, side
        self.bed = bed = _Bed()
        bed.stiffness = soil.stiffness
        bed.weight = soil.density * 9.81
        bed.friction = soil.steel_friction
        bed.adhesion = soil.adhesion
        bed.cohesion = soil.cohesion
        bed.elastic = soil.yield_pressure / soil.stiffness
        bed.flow = wp.zeros(shape, dtype=wp.vec2l, device=device)
        bed.depth = wp.zeros(shape, dtype=float, device=device)
        bed.relief = wp.zeros(shape, dtype=float, device=device)
        bed.out = wp.zeros(shape, dtype=int, device=device)
        bed.gain = wp.zeros(shape, dtype=int, device=device)
        bed.resistance = wp.empty_like(self.partial)
        bed.rise = wp.zeros(self.partial.shape, dtype=float, device=device)
        bed.upper = wp.empty(count, dtype=float, device=device)
        bed.active = wp.zeros(count, dtype=int, device=device)
        bed.moved = wp.zeros(count, dtype=int, device=device)
        bed.has_stored = wp.zeros(count, dtype=int, device=device)
        bed.next_stored = wp.zeros(count, dtype=int, device=device)
        bed.cover = int(np.ceil(max(1.0, 2.0 * _YIELD_DEPTH / dx) / 2))
        bed.top = wp.zeros(shape, dtype=float, device=device)
        bed.chunk_stored = wp.zeros((count, len(cuts)), dtype=int, device=device)
        bed.near = wp.zeros((count, len(cuts)), dtype=int, device=device)
        bed.chunks = wp.zeros((count, len(cuts)), dtype=int, device=device)
        bed.chunk_count = wp.zeros(count, dtype=int, device=device)
        self.work = None
        if wp.get_device(device).is_cuda if parallel is None else parallel:
            self.work = work = _Work()
            rows = min(rows or max(_ROWS, _POOL // count), len(cuts))
            work.motion = wp.empty(count, dtype=_Motion, device=device)
            rounds = -(-len(cuts) // rows)
            work.total = wp.zeros(1 + rounds, dtype=int, device=device)
            work.chunks = wp.empty(count * len(cuts), dtype=int, device=device)
            work.rows = wp.empty(count * rows, dtype=int, device=device)
            words = (len(cuts) + 31) // 32
            work.hits = wp.zeros((count, _CHUNK, words), dtype=wp.uint32, device=device)
            work.count = wp.zeros((count, _CHUNK), dtype=int, device=device)
            work.longest = wp.zeros(count, dtype=int, device=device)
            work.sample = wp.empty((count, len(cuts), _CHUNK), dtype=int, device=device)
            work.share = wp.empty((count, rows, _CHUNK), dtype=_Share, device=device)

    def apply(self, height, compaction, pose, velocity, wrench):
        device = self.partial.device
        bed = self.bed
        count = self.partial.shape[0]
        wp.launch(_prep_upper, count, [bed], device=device)
        wp.launch(_upper, self.partial.shape, [height, pose, self.dx, bed], device=device)
        wp.launch(_classify, count, [pose, self._lo, self._hi, bed], device=device)
        wp.launch(_tops, bed.top.shape, [height, pose, self.dx, bed], device=device)
        wp.launch(_near, bed.near.shape, [pose, *self._boxes, bed], device=device)
        wp.launch(_select, count, [bed], device=device)
        if self.work is None:
            args = [height, bed, pose, velocity, self.points, self.areas, self.dx, self.dt]
            lanes = 1 if device.is_cuda else _CHUNK
            args += [self.stored, self.partial, lanes]
            wp.launch(_contact, (count, _CHUNK // lanes), args, device=device)
        else:
            self._parallel_contact(height, pose, velocity)
        transfer = [height, compaction, pose, self.dx, bed]
        wp.launch(_push, bed.flow.shape, transfer, device=device)
        wp.launch(_commit, self.partial.shape, transfer, device=device)
        args = [self.partial, wrench, velocity, self.dt, bed]
        wp.launch(_sum, count, args, device=device)

    def _parallel_contact(self, height, pose, velocity):
        bed, work, device = self.bed, self.work, self.partial.device
        count, chunks = bed.chunks.shape
        soil = [height, bed, self.points]
        step = [self.dx, self.dt, self.stored, work]
        work.total.zero_()
        args = [height, pose, velocity, self.dx, bed, work]
        wp.launch(_aim, count, args, device=device)
        args = [bed.chunk_count, chunks, 0, work.total, 0, work.chunks]
        wp.launch(_queue, bed.chunks.shape, args, device=device)
        blocks = min(_BLOCKS, len(work.chunks))
        wp.launch(_screen, (blocks, _CHUNK), [*soil, *step, blocks], device=device)
        wp.launch(_rank, self.partial.shape, [bed, work], device=device)
        rows = work.share.shape[1]
        blocks = min(_BLOCKS, len(work.rows))
        for slot, first in enumerate(range(0, chunks, rows), 1):
            size = count, min(rows, chunks - first)
            args = [work.longest, chunks, first, work.total, slot, work.rows]
            wp.launch(_queue, size, args, device=device)
            args = [*soil, self.areas, *step, slot, first, blocks]
            wp.launch(_spread, (blocks, _CHUNK), args, device=device)
            wp.launch(_gather, self.partial.shape, [bed, work, first, self.partial], device=device)

    def reset(self, mask=None):
        bed = self.bed
        if mask is None:
            self.stored.zero_()
            bed.has_stored.zero_()
            bed.chunk_stored.zero_()
        else:
            mask = np.asarray(mask)
            if mask.shape != (self.stored.shape[0],) or mask.dtype != np.bool_:
                raise ValueError("Expected one boolean per world")
            device = self.stored.device
            selected = wp.array(mask, dtype=wp.bool, device=device)
            bed.has_stored.zero_()
            args = [selected, self.stored, bed.has_stored, bed.chunk_stored]
            wp.launch(_reset, bed.chunk_stored.shape, args, device=device)
        scratch = [bed.flow, bed.depth, bed.relief, bed.out, bed.gain]
        if self.work is not None:
            scratch.append(self.work.hits)
        for array in scratch:
            array.zero_()
