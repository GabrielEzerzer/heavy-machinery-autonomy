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
_GROUP = 32
_GROUPS = _CHUNK // _GROUP
_BLOCKS = 1024
_ROWS = 1024
_POOL = 2**14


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
    chunks: wp.array3d(dtype=int)
    chunk_count: wp.array2d(dtype=int)
    busy: wp.array(dtype=int)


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
class _Share:
    force: wp.spatial_vector
    relief: wp.spatial_vector
    sweep: wp.spatial_vector


@wp.struct
class _Work:
    motion: wp.array(dtype=_Motion)
    total: wp.array(dtype=int)
    groups: wp.array(dtype=int)
    hits: wp.array3d(dtype=wp.uint32)
    sample: wp.array3d(dtype=int)
    count: wp.array2d(dtype=int)
    longest: wp.array2d(dtype=int)
    base: wp.array2d(dtype=int)
    rows: wp.array(dtype=int)
    share: wp.array2d(dtype=_Share)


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
    w, u = wp.tid()
    if bed.busy[w] == 0:
        return
    side = bed.flow.shape[1]
    n = height.shape[1]
    start = _start(pose[w, 1], dx, n, side)
    i = start[0] + u
    if i < 0 or i >= n:
        return
    top = wp.float32(-_DEPTH)
    for j in range(wp.max(0, start[1]), wp.min(n, start[1] + side)):
        top = wp.max(top, height[w, i, j])
    if top > bed.upper[w]:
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


@wp.func
def _buried(
    height: wp.array3d(dtype=float),
    bucket: wp.transform,
    twist: wp.spatial_vector,
    centre: wp.vec3,
    half: wp.vec3,
    dx: float,
    dt: float,
    w: int,
):
    """Whether soil under any sample of a group could rise above the group's lowest point."""
    n = height.shape[1]
    turn = wp.quat_to_matrix(wp.transform_get_rotation(bucket))
    reach = wp.vec3(
        wp.dot(wp.abs(turn[0]), half), wp.dot(wp.abs(turn[1]), half), wp.dot(wp.abs(turn[2]), half)
    )
    r = turn @ centre
    p = wp.transform_get_translation(bucket) + r
    floor = wp.max(-_DEPTH, p[2] - reach[2] - 1.0e-5)
    spin = wp.spatial_top(twist)
    speed = wp.spatial_bottom(twist) + wp.cross(spin, r)
    spread = wp.length(spin) * wp.length(reach)
    cover = 0.5 * (1.0 + wp.max(1.0, 2.0 * _YIELD_DEPTH / dx)) + 0.01
    x = p[0] / dx + 0.5 * float(n - 1)
    y = p[1] / dx + 0.5 * float(n - 1)
    dr = (reach[0] + wp.min(dx, dt * (wp.abs(speed[0]) + spread))) / dx
    dc = (reach[1] + wp.min(dx, dt * (wp.abs(speed[1]) + spread))) / dx
    edge = float(n - 1)
    top, bottom = wp.clamp(x - dr, 0.0, edge) - cover, wp.clamp(x + dr, 0.0, edge) + cover
    left, right = wp.clamp(y - dc, 0.0, edge) - cover, wp.clamp(y + dc, 0.0, edge) + cover
    for row in range(wp.max(0, int(wp.ceil(top))), wp.min(n - 1, int(wp.floor(bottom))) + 1):
        for col in range(wp.max(0, int(wp.ceil(left))), wp.min(n - 1, int(wp.floor(right))) + 1):
            if height[w, row, col] > floor:
                return True
    return False


@wp.kernel
def _near(
    height: wp.array3d(dtype=float),
    pose: wp.array2d(dtype=wp.transform),
    velocity: wp.array2d(dtype=wp.spatial_vector),
    lo: wp.array(dtype=wp.vec3),
    hi: wp.array(dtype=wp.vec3),
    centre: wp.array(dtype=wp.vec3),
    half: wp.array(dtype=wp.vec3),
    dx: float,
    dt: float,
    bed: _Bed,
):
    """Mark, bit by bit, the groups of a chunk that may touch soil or still hold energy."""
    w, c = wp.tid()
    active = bed.active[w]
    if active == 0:
        return
    near = wp.int32(0)
    low = active == 1 and _box_min_z(pose[w, 1], lo[c], hi[c]) - 1.0e-5 < bed.upper[w]
    for g in range(wp.min(_GROUPS, centre.shape[0] - c * _GROUPS)):
        k = c * _GROUPS + g
        if bed.chunk_stored[w, k] != 0:
            bed.chunk_stored[w, k] = 0
            near |= 1 << g
        elif low and _buried(height, pose[w, 1], velocity[w, 1], centre[k], half[k], dx, dt, w):
            near |= 1 << g
    bed.near[w, c] = near


@wp.kernel
def _select(bed: _Bed):
    w, g = wp.tid()
    count = wp.int32(0)
    if bed.active[w] != 0:
        for c in range(bed.near.shape[1]):
            if (bed.near[w, c] >> g) & 1 != 0:
                bed.chunks[w, g, count] = c
                count += 1
    bed.chunk_count[w, g] = count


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
def _place(m: _Motion, r: wp.vec3, speed: wp.vec3, dx: float, dt: float, n: int):
    """The row, column and height a sample meets the soil at, at most one cell ahead of it."""
    motion = dt * wp.vec3(speed[0], speed[1], 0.0)
    p = wp.transform_get_translation(m.bucket) + r + motion * (dx / wp.max(dx, wp.length(motion)))
    return wp.vec3(p[0] / dx + 0.5 * float(n - 1), p[1] / dx + 0.5 * float(n - 1), p[2])


@wp.func
def _clear_of(height: wp.array3d(dtype=float), bed: _Bed, m: _Motion, at: wp.vec3, w: int):
    """Whether a sample is off the grid, over empty ground or above every column near it."""
    n, side = height.shape[1], bed.flow.shape[1]
    edge = float(n) - 0.5
    if at[0] < -0.5 or at[0] >= edge or at[1] < -0.5 or at[1] >= edge:
        return True
    i = int(wp.clamp(at[0], 0.0, float(n - 1)) + 0.5)
    j = int(wp.clamp(at[1], 0.0, float(n - 1)) + 0.5)
    u, v = i - m.start[0], j - m.start[1]
    if 0 <= u and u < side and 0 <= v and v < side and wp.max(-_DEPTH, at[2]) >= bed.top[w, u, v]:
        return True
    return height[w, i, j] <= -_DEPTH


@wp.func
def _reaches(
    height: wp.array3d(dtype=float),
    bed: _Bed,
    m: _Motion,
    point: wp.vec3,
    dx: float,
    dt: float,
    w: int,
):
    """Whether soil stands above a sample. False only where _react would do nothing."""
    n = height.shape[1]
    r = wp.transform_vector(m.bucket, point)
    if wp.transform_get_translation(m.bucket)[2] + r[2] >= m.upper:
        return False
    speed = wp.spatial_bottom(m.twist) + wp.cross(wp.spatial_top(m.twist), r)
    at = _place(m, r, speed, dx, dt, n)
    if _clear_of(height, bed, m, at, w):
        return False
    floor = wp.max(-_DEPTH, at[2])
    left = int(wp.floor(wp.clamp(at[0], 0.0, float(n - 1)) - 0.5 * (m.width - 1.0)))
    back = int(wp.floor(wp.clamp(at[1], 0.0, float(n - 1)) - 0.5 * (m.width - 1.0)))
    for col in range(wp.max(0, back), wp.min(n, back + m.size)):
        for row in range(wp.max(0, left), wp.min(n, left + m.size)):
            if height[w, row, col] > floor:
                return True
    return False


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
    bucket, twist, start = m.bucket, m.twist, m.start
    origin = wp.transform_get_translation(bucket)
    n = height.shape[1]
    r = wp.transform_vector(bucket, points[k])
    energy = wp.float32(stored[w, k])
    if energy != 0.0:
        stored[w, k] = 0.0
    if origin[2] + r[2] >= m.upper:
        return out
    speed = wp.spatial_bottom(twist) + wp.cross(wp.spatial_top(twist), r)
    at = _place(m, r, speed, dx, dt, n)
    if _clear_of(height, bed, m, at, w):
        return out
    x = wp.clamp(at[0], 0.0, float(n - 1))
    y = wp.clamp(at[1], 0.0, float(n - 1))
    floor = wp.max(-_DEPTH, at[2])
    left = int(wp.floor(x - 0.5 * (m.width - 1.0)))
    back = int(wp.floor(y - 0.5 * (m.width - 1.0)))
    horizontal = wp.vec3(speed[0], speed[1], 0.0)
    tooth = points[k][2] >= BUCKET_LENGTH - _TOOTH
    drawing = wp.dot(horizontal, m.forward) * wp.dot(m.mouth, m.forward) > 0.0
    push = horizontal
    if tooth or (drawing and at[2] >= m.lip[2] + points[k][1] * m.span[2]):
        push = wp.dot(horizontal, m.across) * m.across
    sliding = push if tooth and drawing else horizontal
    drag_limit = _DAMPING * wp.length(sliding)
    patch = wp.vec4()
    low = height[w, int(x + 0.5), int(y + 0.5)]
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
        bed.chunk_stored[w, k // _GROUP] = 1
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
):
    """Sum the reactions of every 256th sample in order, one world after another."""
    w = wp.tid()
    active = bed.active[w]
    if active == 0:
        return
    for lane in range(_CHUNK):
        partial[w, lane] = wp.spatial_vector()
        bed.resistance[w, lane] = wp.spatial_vector()
    m = _motion(pose, velocity, bed, dx, height.shape[1], w)
    moved = wp.int32(0)
    kept = wp.int32(0)
    for g in range(_GROUPS):
        for c in range(bed.chunk_count[w, g]):
            base = bed.chunks[w, g, c] * _CHUNK
            stop = wp.min((g + 1) * _GROUP, points.shape[0] - base)
            for lane in range(g * _GROUP, stop):
                if active == 2:
                    stored[w, base + lane] = 0.0
                    continue
                out = _react(height, bed, m, points, areas, dx, dt, stored, w, base + lane)
                moved |= out.moved
                kept |= out.stored
                partial[w, lane] += out.force
                if out.moved != 0:
                    bed.resistance[w, lane] += out.relief
                    bed.resistance[w, lane] += out.sweep
    if moved != 0:
        bed.moved[w] = 1
    if kept != 0:
        bed.next_stored[w] = 1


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
    for g in range(_GROUPS):
        work.longest[w, g] = 0


@wp.kernel
def _queue(bed: _Bed, work: _Work):
    """List the groups near soil in every world, in any order."""
    w, c = wp.tid()
    if bed.active[w] == 0 or bed.near[w, c] == 0:
        return
    bits = wp.uint32(bed.near[w, c])
    item = wp.atomic_add(work.total, 0, int(wp.bit_count(bits)))
    for g in range(_GROUPS):
        if (bits >> wp.uint32(g)) & wp.uint32(1) != wp.uint32(0):
            work.groups[item] = (w * bed.near.shape[1] + c) * _GROUPS + g
            item += 1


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
    """Mark the samples that meet soil."""
    block, i = wp.tid()
    chunks = bed.near.shape[1]
    for item in range(block, work.total[0], blocks):
        group = work.groups[item]
        lane = (group % _GROUPS) * _GROUP + i
        w, c = group // _GROUPS // chunks, group // _GROUPS % chunks
        k = c * _CHUNK + lane
        if k >= points.shape[0]:
            continue
        if bed.active[w] == 1 and _reaches(height, bed, work.motion[w], points[k], dx, dt, w):
            wp.atomic_or(work.hits, w, c // 32, lane, wp.uint32(1) << wp.uint32(c % 32))
        elif stored[w, k] != 0.0:
            stored[w, k] = 0.0


@wp.kernel
def _rank(bed: _Bed, work: _Work):
    """List each lane's samples in soil, in order."""
    w, lane = wp.tid()
    count = wp.int32(0)
    if bed.active[w] == 1:
        for word in range(work.hits.shape[1]):
            bits = wp.uint32(work.hits[w, word, lane])
            if bits == wp.uint32(0):
                continue
            work.hits[w, word, lane] = wp.uint32(0)
            while bits != wp.uint32(0):
                rest = bits & (bits - wp.uint32(1))
                place = int(wp.bit_count((bits ^ rest) - wp.uint32(1)))
                work.sample[w, count, lane] = (32 * word + place) * _CHUNK + lane
                bits = rest
                count += 1
        if count > 0:
            wp.atomic_max(work.longest, w, lane // _GROUP, count)
    work.count[w, lane] = count


@wp.kernel
def _allot(work: _Work):
    """Give each group of lanes rows for its reactions, or none once the rows run out."""
    w, g = wp.tid()
    work.base[w, g] = -1
    count = work.longest[w, g]
    if count == 0:
        return
    size = work.rows.shape[0]
    base = wp.atomic_add(work.total, 1, count)
    fits = base + count <= size
    if fits:
        work.base[w, g] = base
    for row in range(base, wp.min(base + count, size)):
        work.rows[row] = wp.where(fits, w * _GROUPS + g, -1)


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
    blocks: int,
):
    """Work out the reaction of every sample in soil, all at once."""
    block, i = wp.tid()
    for item in range(block, wp.min(work.total[1], work.rows.shape[0]), blocks):
        owner = work.rows[item]
        if owner < 0:
            continue
        w, g = owner // _GROUPS, owner % _GROUPS
        lane, row = g * _GROUP + i, item - work.base[w, g]
        if row >= work.count[w, lane]:
            continue
        k = work.sample[w, row, lane]
        out = _react(height, bed, work.motion[w], points, areas, dx, dt, stored, w, k)
        share = _Share()
        share.force = out.force
        share.relief = out.relief
        share.sweep = out.sweep
        work.share[item, i] = share
        if out.moved != 0:
            bed.moved[w] = 1
        if out.stored != 0:
            bed.next_stored[w] = 1


@wp.kernel
def _gather(
    height: wp.array3d(dtype=float),
    bed: _Bed,
    points: wp.array(dtype=wp.vec3),
    areas: wp.array(dtype=wp.vec3),
    dx: float,
    dt: float,
    stored: wp.array2d(dtype=float),
    work: _Work,
    partial: wp.array2d(dtype=wp.spatial_vector),
):
    """Sum each lane's reactions in the order the processor does. Work out any that had no row."""
    w, lane = wp.tid()
    if bed.active[w] != 1:
        return
    base = work.base[w, lane // _GROUP]
    total = wp.spatial_vector()
    resistance = wp.spatial_vector()
    for row in range(work.count[w, lane]):
        if base >= 0:
            share = work.share[base + row, lane % _GROUP]
            total += share.force
            resistance += share.relief
            resistance += share.sweep
            continue
        k = work.sample[w, row, lane]
        out = _react(height, bed, work.motion[w], points, areas, dx, dt, stored, w, k)
        total += out.force
        resistance += out.relief
        resistance += out.sweep
        if out.moved != 0:
            bed.moved[w] = 1
        if out.stored != 0:
            bed.next_stored[w] = 1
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
    bed_change: wp.array(dtype=wp.float64),
):
    w, lane = wp.tid()
    if bed.moved[w] == 0:
        return
    pushed = wp.float64(0.0)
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
        h = height[w, i, j]
        c = compaction[w, i, j]
        released = 0.0
        if loss > 0:
            released = wp.min(c, wp.round(float(loss) * c / (_DEPTH + h + c)) / _UNITS)
        dm = float(gain - loss) / _UNITS
        dh = dm + released
        rise += 0.5 * (dm * (2.0 * h + dm) + released * (_DEPTH + h + dm) + dh * c)
        height[w, i, j] = wp.max(-_DEPTH, h + dh)
        compaction[w, i, j] = c - released
        pushed += wp.float64(height[w, i, j]) - wp.float64(h)
        pushed += wp.float64(compaction[w, i, j]) - wp.float64(c)
    bed.rise[w, lane] = bed.weight * dx * dx * rise
    if bed_change and pushed != wp.float64(0.0):
        wp.atomic_add(bed_change, w, pushed)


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
    for k in range(c * _GROUP, wp.min((c + 1) * _GROUP, stored.shape[1])):
        if mask[w]:
            stored[w, k] = 0.0
        elif stored[w, k] != 0.0:
            count += 1
    chunk_stored[w, c] = 1 if count != 0 else 0
    if count != 0:
        wp.atomic_max(has_stored, w, 1)


class Shell:
    def __init__(self, model, count, dx, dt, device, soil=SAND, parallel=None):
        points, areas = _samples(model, min(dx / 2, _YIELD_DEPTH / 3))
        self.points = wp.array(points, dtype=wp.vec3, device=device)
        self.areas = wp.array(areas, dtype=wp.vec3, device=device)
        self.partial = wp.empty((count, _CHUNK), dtype=wp.spatial_vector, device=device)
        self.stored = wp.zeros((count, len(points)), dtype=float, device=device)
        cuts = np.arange(0, len(points), _GROUP)
        low, high = np.minimum.reduceat(points, cuts), np.maximum.reduceat(points, cuts)
        low[0], high[0] = np.minimum(low[0], 0.0), np.maximum(high[0], 0.0)
        whole = np.arange(0, len(cuts), _GROUPS)
        lo, hi = np.minimum.reduceat(low, whole), np.maximum.reduceat(high, whole)
        self._boxes = [wp.array(a, dtype=wp.vec3, device=device) for a in (lo, hi)]
        groups = 0.5 * (low + high), 0.5 * (high - low)
        self._groups = [wp.array(a, dtype=wp.vec3, device=device) for a in groups]
        self._lo, self._hi = wp.vec3(*lo.min(axis=0)), wp.vec3(*hi.max(axis=0))
        self.dx, self.dt = dx, dt
        self.change = None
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
        bed.busy = wp.ones(count, dtype=int, device=device)
        bed.moved = wp.zeros(count, dtype=int, device=device)
        bed.has_stored = wp.zeros(count, dtype=int, device=device)
        bed.next_stored = wp.zeros(count, dtype=int, device=device)
        bed.cover = int(np.ceil(max(1.0, 2.0 * _YIELD_DEPTH / dx) / 2))
        bed.top = wp.zeros(shape, dtype=float, device=device)
        bed.chunk_stored = wp.zeros((count, len(cuts)), dtype=int, device=device)
        bed.near = wp.zeros((count, len(whole)), dtype=int, device=device)
        self._work = None
        if wp.get_device(device).is_cuda if parallel is None else parallel:
            chunks = len(whole)
            rows = min(count * _GROUPS * chunks, max(_POOL, _ROWS * count))
            self._work = work = _Work()
            work.motion = wp.empty(count, dtype=_Motion, device=device)
            work.total = wp.zeros(2, dtype=int, device=device)
            work.groups = wp.empty(count * _GROUPS * chunks, dtype=int, device=device)
            work.hits = wp.zeros((count, -(-chunks // 32), _CHUNK), dtype=wp.uint32, device=device)
            work.sample = wp.empty((count, chunks, _CHUNK), dtype=int, device=device)
            work.count = wp.empty((count, _CHUNK), dtype=int, device=device)
            work.longest = wp.empty((count, _GROUPS), dtype=int, device=device)
            work.base = wp.empty((count, _GROUPS), dtype=int, device=device)
            work.rows = wp.empty(rows, dtype=int, device=device)
            work.share = wp.empty((rows, _GROUP), dtype=_Share, device=device)
        else:
            bed.chunks = wp.zeros((count, _GROUPS, len(whole)), dtype=int, device=device)
            bed.chunk_count = wp.zeros((count, _GROUPS), dtype=int, device=device)

    def apply(self, height, compaction, pose, velocity, wrench):
        device = self.partial.device
        bed = self.bed
        count = self.partial.shape[0]
        wp.launch(_prep_upper, count, [bed], device=device)
        wp.launch(_upper, bed.flow.shape[:2], [height, pose, self.dx, bed], device=device)
        wp.launch(_classify, count, [pose, self._lo, self._hi, bed], device=device)
        wp.launch(_tops, bed.top.shape, [height, pose, self.dx, bed], device=device)
        boxes = [*self._boxes, *self._groups, self.dx, self.dt, bed]
        wp.launch(_near, bed.near.shape, [height, pose, velocity, *boxes], device=device)
        if self._work is None:
            wp.launch(_select, bed.chunk_count.shape, [bed], device=device)
            args = [height, bed, pose, velocity, self.points, self.areas, self.dx, self.dt]
            wp.launch(_contact, count, [*args, self.stored, self.partial], device=device)
        else:
            self._parallel_contact(height, pose, velocity)
        transfer = [height, compaction, pose, self.dx, bed]
        wp.launch(_push, bed.flow.shape, transfer, device=device)
        wp.launch(_commit, self.partial.shape, [*transfer, self.change], device=device)
        args = [self.partial, wrench, velocity, self.dt, bed]
        wp.launch(_sum, count, args, device=device)

    def _parallel_contact(self, height, pose, velocity):
        """The same sums as _contact, with every sample in soil worked out side by side."""
        bed, work, device = self.bed, self._work, self.partial.device
        step = [self.dx, self.dt, self.stored, work]
        steel = [height, bed, self.points, self.areas, *step]
        work.total.zero_()
        args = [height, pose, velocity, self.dx, bed, work]
        wp.launch(_aim, len(work.motion), args, device=device)
        wp.launch(_queue, bed.near.shape, [bed, work], device=device)
        blocks = min(_BLOCKS, len(work.groups))
        args = [height, bed, self.points, *step, blocks]
        wp.launch(_screen, (blocks, _GROUP), args, device=device)
        wp.launch(_rank, work.count.shape, [bed, work], device=device)
        wp.launch(_allot, work.base.shape, [work], device=device)
        blocks = min(_BLOCKS, len(work.rows))
        wp.launch(_spread, (blocks, _GROUP), [*steel, blocks], device=device)
        wp.launch(_gather, work.count.shape, [*steel, self.partial], device=device)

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
        if self._work is not None:
            scratch.append(self._work.hits)
        for array in scratch:
            array.zero_()
