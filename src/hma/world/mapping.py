"""Compiled loops of the onboard map. Numba compiles them on first use and keeps them on disk.

Every value that reaches the map is rounded as the array operation it names would round it.
A yes or no that lies within SLACK of its limit is reported instead of decided.
"""

import math

import numpy as np
from numba import njit

SLACK = 1e-9
TILE, BLOCK = 8, 8
SURFACE = np.dtype(
    [
        ("z", "f8"),
        ("var", "f8"),
        ("bias", "f8"),
        ("time", "f8"),
        ("anchor", "f8"),
        ("seen", "i4"),
        ("missed", "i2"),
        ("withdrawn", "?"),
    ],
    align=True,
)
RETURN = np.dtype([("z", "f8"), ("noise", "f8"), ("bias", "f8")])
PART = np.dtype([("z", "f8"), ("noise", "f8"), ("bias", "f8"), ("column", "i8")])


@njit(cache=True, error_model="numpy")
def metres(image, depth, near, far):
    """Fill depth in metres, NaN without a return, and the nearest and farthest per tile."""
    height, width = image.shape
    for top in range(0, height, TILE):
        for left in range(0, width, TILE):
            low, high = 65536, 0
            for r in range(top, min(top + TILE, height)):
                for c in range(left, min(left + TILE, width)):
                    mm = int(image[r, c])
                    depth[r, c] = mm / 1000 if mm > 0 else np.nan
                    low, high = min(low, mm if mm > 0 else 65536), max(high, mm)
            near[top // TILE, left // TILE] = low / 1000
            far[top // TILE, left // TILE] = high / 1000


@njit(cache=True, error_model="numpy")
def _span(centre, sides, near, focal, middle, size, corner):
    """Pixels that can show a box in front of near, as a first and an end index per image axis."""
    for i in range(8):
        for a in range(3):
            corner[i, a] = centre[a]
            for b in range(3):
                corner[i, a] += sides[a, b] if i >> b & 1 else -sides[a, b]
    low0 = low1 = np.inf
    high0 = high1 = -np.inf
    for i in range(8):
        for b in range(-1, 3):
            j, share = i, 0.0
            if b < 0:
                if corner[i, 2] < near:
                    continue
            else:
                j = i | 1 << b
                if (corner[i, 2] < near) == (corner[j, 2] < near):
                    continue
                share = (near - corner[i, 2]) / (corner[j, 2] - corner[i, 2])
            z = corner[i, 2] + share * (corner[j, 2] - corner[i, 2])
            u = (corner[i, 0] + share * (corner[j, 0] - corner[i, 0])) / z * focal[0] + middle[0]
            v = (corner[i, 1] + share * (corner[j, 1] - corner[i, 1])) / z * focal[1] + middle[1]
            low0, high0, low1, high1 = min(low0, u), max(high0, u), min(low1, v), max(high1, v)
    if not low0 <= high0:
        return 0, 0, 0, 0
    return (
        int(min(max(low0 - 2, 0), size[0])),
        int(min(max(high0 + 2, 0), size[0])),
        int(min(max(low1 - 2, 0), size[1])),
        int(min(max(high1 + 2, 0), size[1])),
    )


@njit(cache=True)
def hide(depth, near, far, across, down, matrix, frames, centres, halves, machine, unsure):
    """Mark the pixels whose return lies inside a box.

    frames turn the camera's axes into each box's axes and centres are seen from the camera.
    """
    focal, middle = (matrix[0, 0], matrix[1, 1]), (matrix[0, 2], matrix[1, 2])
    size, sides, corner = (depth.shape[1], depth.shape[0]), np.empty((3, 3)), np.empty((8, 3))
    nearest, farthest = near.min(), far.max()
    for k in range(len(frames)):
        m, h = frames[k], halves[k]
        for a in range(3):
            for b in range(3):
                sides[a, b] = m[a, b] * (h[b] + 2 * SLACK)
        reach = abs(sides[2, 0]) + abs(sides[2, 1]) + abs(sides[2, 2])
        unsure[k] = False
        front, back = centres[k, 2] - reach, centres[k, 2] + reach
        if front > farthest or back < nearest:
            continue
        clip = nearest * (1 - 1e-9)
        left, right, top, bottom = _span(centres[k], sides, clip, focal, middle, size, corner)
        c0, c1, c2 = centres[k]
        o0 = c0 * m[0, 0] + c1 * m[1, 0] + c2 * m[2, 0]
        o1 = c0 * m[0, 1] + c1 * m[1, 1] + c2 * m[2, 1]
        o2 = c0 * m[0, 2] + c1 * m[1, 2] + c2 * m[2, 2]
        m00, m01, m02 = m[0, 0], m[0, 1], m[0, 2]
        h0, h1, h2 = h[0], h[1], h[2]
        close = 0
        for i in range(top // TILE, (bottom + TILE - 1) // TILE):
            for j in range(left // TILE, (right + TILE - 1) // TILE):
                if near[i, j] > back or far[i, j] < front:
                    continue
                first, end = j * TILE, min(j * TILE + TILE, size[0])
                for r in range(i * TILE, min(i * TILE + TILE, size[1])):
                    y = down[r]
                    s0 = y * m[1, 0] + m[2, 0]
                    s1 = y * m[1, 1] + m[2, 1]
                    s2 = y * m[1, 2] + m[2, 2]
                    row, own = depth[r], machine[r]
                    for c in range(first, end):
                        d, x = row[c], across[c]
                        a0 = abs((x * m00 + s0) * d - o0)
                        a1 = abs((x * m01 + s1) * d - o1)
                        a2 = abs((x * m02 + s2) * d - o2)
                        inner = (a0 < h0 - SLACK) & (a1 < h1 - SLACK) & (a2 < h2 - SLACK)
                        outer = (a0 <= h0 + SLACK) & (a1 <= h1 + SLACK) & (a2 <= h2 + SLACK)
                        own[c] |= inner
                        close += outer & ~inner
        unsure[k] = close > 0


@njit(cache=True)
def gather(depth, machine, grid, sight, distance):
    """Line up the direction and range of every return that is not the machine."""
    n = 0
    height, width = depth.shape
    for r in range(height):
        row, own, rays = depth[r], machine[r], grid[r]
        c = 0
        while c < width:
            if own[c] or row[c] != row[c]:
                c += 1
                continue
            start = c
            while c < width and not own[c] and row[c] == row[c]:
                c += 1
            for i in range(c - start):
                distance[n + i] = row[start + i]
            for i in range(c - start):
                for a in range(3):
                    sight[n + i, a] = rays[start + i, a]
            n += c - start
    return n


@njit(cache=True)
def _pairwise(a, low, high):
    """Add a run of numbers in the order NumPy adds them."""
    n = high - low
    if n < 8:
        total = -0.0
        for i in range(low, high):
            total += a[i]
        return total
    if n > 128:
        half = n // 2
        half -= half % 8
        return _pairwise(a, low, low + half) + _pairwise(a, low + half, high)
    r0, r1, r2, r3 = a[low], a[low + 1], a[low + 2], a[low + 3]
    r4, r5, r6, r7 = a[low + 4], a[low + 5], a[low + 6], a[low + 7]
    end = low + n - n % 8
    for i in range(low + 8, end, 8):
        r0 += a[i]
        r1 += a[i + 1]
        r2 += a[i + 2]
        r3 += a[i + 3]
        r4 += a[i + 4]
        r5 += a[i + 5]
        r6 += a[i + 6]
        r7 += a[i + 7]
    total = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
    for i in range(end, high):
        total += a[i]
    return total


@njit(cache=True)
def _mean(a, low, high):
    """The mean of a run, bit for bit np.add.reduceat over its length."""
    total = a[low]
    if high - low > 1:
        total += _pairwise(a, low + 1, high)
    return total / (high - low)


@njit(cache=True, error_model="numpy")
def locate(sight, distance, eye, plan, errors, column, z, noise, bias):
    """The column, height, noise and calibration allowance of every return, -1 off the map."""
    half, cell, n, _ = plan
    factor, divisor, angle, scale, mount = errors
    e0, e1, e2 = eye[0], eye[1], eye[2]
    for i in range(len(distance)):
        d, slope = distance[i], abs(sight[i, 2])
        x, y = sight[i, 0] * d + e0, sight[i, 1] * d + e1
        z[i] = sight[i, 2] * d + e2
        a, b = math.floor((x + half) / cell), math.floor((y + half) / cell)
        inside = (a >= 0) & (a < n) & (b >= 0) & (b < n)
        column[i] = a * n + b if inside else -1.0
        x, y = x - e0, y - e1
        blur, reach = factor * (d * d) / divisor * slope, math.sqrt(x * x + y * y) * angle
        stretch = d * scale * slope
        noise[i], bias[i] = blur * blur, reach * reach + stretch * stretch + mount


@njit(cache=True)
def surfaces(column, z, noise, bias, gap, count, first, returns, touched, parts):
    """Sort returns into columns, split each column at height gaps and average every part.

    Give the number of parts. They come column by column, lowest first. count is zero for every
    column before and after. Equal heights keep their order.
    """
    held = 0
    for i in range(len(column) - 1, -1, -1):
        c = int(column[i])
        if c >= 0:
            if not count[c]:
                touched[held] = c
                held += 1
            count[c] += 1
    end = 0
    for k in range(held):
        c = touched[k]
        first[c] = end
        end += count[c]
        count[c] = 0
    for i in range(len(column) - 1, -1, -1):
        c = int(column[i])
        if c < 0:
            continue
        low, height = first[c], z[i]
        at = low + count[c]
        count[c] += 1
        while at > low and returns[at - 1].z >= height:
            returns[at] = returns[at - 1]
            at -= 1
        returns[at].z, returns[at].noise, returns[at].bias = height, noise[i], bias[i]
    heights, noises, biases = returns["z"], returns["noise"], returns["bias"]
    found = start = 0
    for k in range(held):
        c = touched[k]
        end = start + count[c]
        count[c] = 0
        while start < end:
            stop = start + 1
            while stop < end and heights[stop] - heights[stop - 1] <= gap:
                stop += 1
            part = parts[found]
            part.column = c
            part.z = _mean(heights, start, stop)
            part.noise = _mean(noises, start, stop)
            part.bias = _mean(biases, start, stop)
            found += 1
            start = stop
    return found


@njit(cache=True)
def settle(parts, state, lift, gate, out):
    """Offsets between settled ground and this view of it, where they are close to the last one."""
    found = 0
    for i in range(len(parts)):
        best, chosen, height = np.inf, 0.0, parts[i].z
        for k in range(state.shape[1]):
            offset = state[parts[i].column, k].anchor - height
            off = abs(offset - lift)
            if off <= gate and off < best:
                best, chosen = off, offset
        if best < np.inf:
            out[found] = chosen
            found += 1
    return found


@njit(cache=True, error_model="numpy")
def merge(parts, lift, spread, time_s, rules, state, used, matched, span):
    """Update the surface each part matches and store the others in the least useful layers.

    A bit per layer in matched marks the surfaces of this view. used marks columns that ever held
    one, and span keeps the range of all heights.
    """
    low_gate, high_gate, drift, confirm, sightings = rules
    layers = state.shape[1]
    rank, fresh = np.empty(layers), np.empty(len(parts) + 1, np.int64)
    layer = np.empty(len(parts) + 1, np.int64)
    start = 0
    while start < len(parts):
        c, end = parts[start].column, start + 1
        while end < len(parts) and parts[end].column == c:
            end += 1
        cells, new, taken = state[c], 0, 0
        used[c] = True
        for i in range(start, end):
            parts[i].z += lift
            parts[i].noise += spread
            height = parts[i].z
            span[0], span[1] = min(span[0], height), max(span[1], height)
            best, chosen = np.inf, 0
            for k in range(layers):
                off = abs(cells[k].z - height)
                if off < best and not cells[k].withdrawn:
                    best, chosen = off, k
            layer[i] = chosen
            wide = 3 * math.sqrt(cells[chosen].var + parts[i].noise)
            if best >= min(max(wide, low_gate), high_gate):
                fresh[new] = i
                new += 1
                layer[i] = -1
        for i in range(start, end):
            k = layer[i]
            if k < 0 or taken >> k & 1:
                continue
            cell, part = cells[k], parts[i]
            prior = cell.var + drift * (time_s - cell.time)
            gain = prior / (prior + part.noise)
            cell.z += gain * (part.z - cell.z)
            cell.var, cell.bias = (1 - gain) * prior, part.bias
            cell.seen += 1
            cell.missed, cell.time = 0, time_s
            taken |= 1 << k
            if cell.seen == sightings and np.isnan(cell.anchor):
                cell.anchor = cell.z
        if new:
            for k in range(layers):
                cell = cells[k]
                rank[k] = cell.time - 1e3 * (cell.seen < confirm) - 1e6 * cell.withdrawn
                if taken >> k & 1:
                    rank[k] = np.inf
                if np.isnan(cell.z):
                    rank[k] = -1e9
        for i in fresh[: min(new, layers)]:
            k = 0
            for j in range(1, layers):
                if rank[j] < rank[k]:
                    k = j
            if rank[k] == np.inf:
                break
            cell, part = cells[k], parts[i]
            cell.z, cell.var, cell.bias = part.z, part.noise, part.bias
            cell.seen, cell.missed, cell.time = 1, 0, time_s
            cell.withdrawn, cell.anchor = False, np.nan
            taken, rank[k] = taken | 1 << k, np.inf
        matched[c] = taken
        start = end


@njit(cache=True, error_model="numpy")
def _limit(a, x, b, low, high, side):
    """Narrow y in low..high to where a * x + side * y + b can be positive."""
    rest = a * x + b
    if abs(side) < 1e-12:
        return (low, high) if rest > -1e-6 else (1.0, 0.0)
    if side > 0:
        return max(low, -rest / side), high
    return low, min(high, -rest / side)


@njit(cache=True, error_model="numpy")
def pierced(state, used, matched, span, plan, depth, matrix, pose, blur, out):
    """List the surfaces the camera sees through. A negative count means one was too close to call.

    blur turns the square of a range into the depth error that still counts as a hit. Only the
    stretch of each row of columns that the view can reach at any height in span is read.
    """
    half, cell, n, _ = plan
    found = close = 0
    height, width = depth.shape
    ex, ey, ez = pose[0, 3], pose[1, 3], pose[2, 3]
    fx, fy, cx, cy = matrix[0, 0], matrix[1, 1], matrix[0, 2], matrix[1, 2]
    side = np.empty((5, 3))
    for a in range(3):
        side[0, a] = pose[a, 2]
        side[1, a] = fx * pose[a, 0] + (cx + 1) * pose[a, 2]
        side[2, a] = (width + 1 - cx) * pose[a, 2] - fx * pose[a, 0]
        side[3, a] = fy * pose[a, 1] + (cy + 1) * pose[a, 2]
        side[4, a] = (height + 1 - cy) * pose[a, 2] - fy * pose[a, 1]
    edge = np.empty(5)
    for i in range(5):
        edge[i] = max(side[i, 2] * (span[0] - ez), side[i, 2] * (span[1] - ez))
    for row in range(n):
        x = (row + 0.5) * cell - half - ex
        low, high = -half - ey, half - ey
        for i in range(5):
            low, high = _limit(side[i, 0], x, edge[i], low, high, side[i, 1])
        if low > high:
            continue
        begin = row * n + max(math.floor((low + ey + half) / cell) - 1, 0)
        end = row * n + min(math.floor((high + ey + half) / cell) + 2, n)
        for c in range(int(begin), int(end)):
            if not used[c]:
                continue
            y = (c - row * n + 0.5) * cell - half - ey
            for k in range(state.shape[1]):
                t = state[c, k].z - ez
                if t != t or matched[c] >> k & 1:
                    continue
                ahead = x * pose[0, 2] + y * pose[1, 2] + t * pose[2, 2]
                if ahead <= 0.1 + SLACK:
                    close += ahead > 0.1 - SLACK
                    continue
                u = (x * pose[0, 0] + y * pose[1, 0] + t * pose[2, 0]) / ahead * fx + cx
                v = (x * pose[0, 1] + y * pose[1, 1] + t * pose[2, 1]) / ahead * fy + cy
                if not (-1 < u < width + 1 and -1 < v < height + 1):
                    continue
                i, j = math.floor(u + SLACK), math.floor(v + SLACK)
                if i != math.floor(u - SLACK) or j != math.floor(v - SLACK):
                    close += 1
                    continue
                if 0 <= i < width and 0 <= j < height:
                    beyond = depth[int(j), int(i)] - ahead - max(0.05, blur * ahead * ahead)
                    close += abs(beyond) <= SLACK
                    if beyond > 0:
                        out[found] = c * state.shape[1] + k
                        found += 1
    return -1 if close else found


@njit(cache=True)
def drop(index, misses, state):
    """Count a miss for each listed surface and forget those missed too often."""
    for i in index:
        cell = state[i // state.shape[1], i % state.shape[1]]
        cell.missed += 1
        if cell.missed >= misses:
            cell.z = cell.anchor = np.nan
            cell.seen, cell.withdrawn = 0, False


@njit(cache=True)
def _top(cells, confirm):
    """Trust and layer of the highest confirmed surface, current before withdrawn, else (0, 0)."""
    trust, layer = 0, 0
    for k in range(len(cells)):
        if np.isnan(cells[k].z) or cells[k].seen < confirm:
            continue
        now = 2 if cells[k].withdrawn else 1
        if not trust or now < trust or (now == trust and cells[k].z > cells[layer].z):
            trust, layer = now, k
    return trust, layer


@njit(cache=True)
def view(column, state, confirm, trust, height, variance, sigma, seen_s):
    """Trust, height, variance, sigma and last sighting of each column. NaN where unknown."""
    for i in range(len(column)):
        cells = state[column[i]]
        trust[i], k = _top(cells, confirm)
        if trust[i]:
            height[i], variance[i], seen_s[i] = cells[k].z, cells[k].var, cells[k].time
            sigma[i] = math.sqrt(cells[k].var + cells[k].bias)
        else:
            height[i] = variance[i] = sigma[i] = seen_s[i] = np.nan


@njit(cache=True, error_model="numpy")
def lowered(points, lift, plan, limits, state, confirm, column):
    """Columns under the tool, those in contact first. Give the number in contact and in all."""
    half, cell, n, _ = plan
    clear, unknown = limits
    touching = held = 0
    for i in range(len(points)):
        a = math.floor((points[i, 0] + half) / cell)
        b = math.floor((points[i, 1] + half) / cell)
        if not (0 <= a < n and 0 <= b < n):
            continue
        c = int(a) * n + int(b)
        low = points[i, 2] + lift
        trust, k = _top(state[c], confirm)
        column[held] = c
        if low < (state[c, k].z + clear if trust else unknown):
            column[held], column[touching] = column[touching], c
            touching += 1
        held += 1
    return touching, held


@njit(cache=True)
def withdraw(column, reach, n, state):
    """Withdraw every surface within reach cells of these columns and forget their anchors."""
    top, bottom, left, right = n, -1, n, -1
    for c in column:
        x, y = c // n, c % n
        top, bottom, left, right = min(top, x), max(bottom, x), min(left, y), max(right, y)
    size = right - left + 1
    source = np.zeros((bottom - top + 1, size), np.bool_)
    for c in column:
        source[c // n - top, c % n - left] = True
    edge = np.empty(size + 2 * reach + 1, np.int64)
    for x in range(max(top - reach, 0), min(bottom + reach, n - 1) + 1):
        edge[:] = 0
        for a in range(max(top, x - reach), min(bottom, x + reach) + 1):
            wide = int(math.sqrt(reach * reach - (a - x) ** 2))
            for y in range(size):
                if source[a - top, y]:
                    edge[y + reach - wide] += 1
                    edge[y + reach + wide + 1] -= 1
        covered = 0
        for i in range(size + 2 * reach):
            covered += edge[i]
            y = i + left - reach
            if covered and 0 <= y < n:
                cells = state[x * n + y]
                for k in range(len(cells)):
                    cells[k].withdrawn |= not np.isnan(cells[k].z)
                    cells[k].anchor = np.nan
