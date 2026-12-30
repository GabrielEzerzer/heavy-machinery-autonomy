"""Compiled loops of the onboard map. Numba compiles them on first use and keeps them on disk.

Every value that reaches the map is rounded as the array operation it names would round it.
A yes or no that lies within SLACK of its limit is reported instead of decided.
"""

import math

import numpy as np
from numba import njit

SLACK = 1e-9


@njit(cache=True)
def metres(image, depth):
    """Fill depth in metres, NaN without a return. Give the count, nearest and farthest return."""
    count, near, far = 0, 65536, 0
    for r in range(image.shape[0]):
        for c in range(image.shape[1]):
            mm = int(image[r, c])
            depth[r, c] = mm / 1000 if mm > 0 else np.nan
            count += mm > 0
            near = min(near, mm if mm > 0 else 65536)
            far = max(far, mm)
    return count, near / 1000, far / 1000


@njit(cache=True)
def _span(centre, sides, near, focal, middle, size):
    """Pixels that can show a box in front of near, as a first and an end index per image axis."""
    corner = np.empty((8, 3))
    for i in range(8):
        for a in range(3):
            corner[i, a] = centre[a]
            for b in range(3):
                corner[i, a] += sides[a, b] if i >> b & 1 else -sides[a, b]
    low, high = [np.inf, np.inf], [-np.inf, -np.inf]
    for i in range(8):
        for b in range(-1, 3):
            j = i if b < 0 else i | 1 << b
            if (b >= 0 and j == i) or (b < 0 and corner[i, 2] < near):
                continue
            share = 0.0
            if b >= 0:
                if (corner[i, 2] < near) == (corner[j, 2] < near):
                    continue
                share = (near - corner[i, 2]) / (corner[j, 2] - corner[i, 2])
            z = corner[i, 2] + share * (corner[j, 2] - corner[i, 2])
            for a in range(2):
                at = (corner[i, a] + share * (corner[j, a] - corner[i, a])) / z
                at = at * focal[a] + middle[a]
                low[a], high[a] = min(low[a], at), max(high[a], at)
    out = [0, 0, 0, 0]
    for a in range(2):
        if low[a] <= high[a]:
            out[2 * a] = int(min(max(low[a] - 2, 0), size[a]))
            out[2 * a + 1] = int(min(max(high[a] + 2, 0), size[a]))
    return out[0], out[1], out[2], out[3]


@njit(cache=True)
def hide(depth, across, down, matrix, near, far, frames, centres, halves, machine, unsure):
    """Mark the pixels whose return lies inside a box.

    frames turn the camera's axes into each box's axes and centres are seen from the camera.
    """
    focal, middle = (matrix[0, 0], matrix[1, 1]), (matrix[0, 2], matrix[1, 2])
    size, sides = (depth.shape[1], depth.shape[0]), np.empty((3, 3))
    for k in range(len(frames)):
        m, h = frames[k], halves[k]
        reach = 0.0
        for a in range(3):
            for b in range(3):
                sides[a, b] = m[a, b] * (h[b] + 2 * SLACK)
            reach += abs(sides[2, a])
        unsure[k] = False
        if centres[k, 2] - reach > far or centres[k, 2] + reach < near:
            continue
        left, right, top, bottom = _span(centres[k], sides, near * (1 - 1e-9), focal, middle, size)
        c0, c1, c2 = centres[k]
        o0 = c0 * m[0, 0] + c1 * m[1, 0] + c2 * m[2, 0]
        o1 = c0 * m[0, 1] + c1 * m[1, 1] + c2 * m[2, 1]
        o2 = c0 * m[0, 2] + c1 * m[1, 2] + c2 * m[2, 2]
        m00, m01, m02 = m[0, 0], m[0, 1], m[0, 2]
        h0, h1, h2 = h[0], h[1], h[2]
        close = 0
        for r in range(top, bottom):
            y = down[r]
            s0 = y * m[1, 0] + m[2, 0]
            s1 = y * m[1, 1] + m[2, 1]
            s2 = y * m[1, 2] + m[2, 2]
            row, own, x = depth[r], machine[r], across
            for c in range(left, right):
                d = row[c]
                a0 = abs((x[c] * m00 + s0) * d - o0)
                a1 = abs((x[c] * m01 + s1) * d - o1)
                a2 = abs((x[c] * m02 + s2) * d - o2)
                inner = (a0 < h0 - SLACK) & (a1 < h1 - SLACK) & (a2 < h2 - SLACK)
                outer = (a0 <= h0 + SLACK) & (a1 <= h1 + SLACK) & (a2 <= h2 + SLACK)
                own[c] |= inner
                close += outer & ~inner
        unsure[k] = close > 0


@njit(cache=True)
def gather(depth, machine, across, down, sight, distance):
    """Line up the direction and range of every return that is not the machine."""
    n = 0
    for r in range(depth.shape[0]):
        for c in range(depth.shape[1]):
            sight[n, 0], sight[n, 1], sight[n, 2] = across[c], down[r], 1.0
            distance[n] = depth[r, c]
            n += (depth[r, c] == depth[r, c]) & (not machine[r, c])
            if n == len(distance):
                return n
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
def mean(a, low, high):
    """The mean of a run, bit for bit np.add.reduceat over its length."""
    total = a[low]
    if high - low > 1:
        total += _pairwise(a, low + 1, high)
    return total / (high - low)


@njit(cache=True)
def surfaces(sight, distance, eye, grid, errors, scratch, part_column, parts):
    """Sort returns into columns, split each column at height gaps and average every part.

    Give the number of parts. Each has a column, height, noise and bias, lowest first per column.
    """
    half, cell, n, gap = grid
    factor, divisor, angle, scale, mount = errors
    count, first, column, order, touched, z, value = scratch
    held = 0
    for i in range(len(distance)):
        d = distance[i]
        x, y = sight[i, 0] * d + eye[0], sight[i, 1] * d + eye[1]
        z[i] = sight[i, 2] * d + eye[2]
        a, b = math.floor((x + half) / cell), math.floor((y + half) / cell)
        column[i] = -1
        if 0 <= a < n and 0 <= b < n:
            c = int(a) * n + int(b)
            column[i] = c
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
    for i in range(len(distance)):
        c = column[i]
        if c >= 0:
            low, at = first[c], first[c] + count[c]
            count[c] += 1
            while at > low and z[order[at - 1]] > z[i]:
                order[at] = order[at - 1]
                at -= 1
            order[at] = i
    found = start = 0
    for k in range(held):
        c = touched[k]
        end = start + count[c]
        count[c] = 0
        for j in range(start, end):
            i = order[j]
            d, slope = distance[i], abs(sight[i, 2])
            x, y = sight[i, 0] * d + eye[0], sight[i, 1] * d + eye[1]
            blur = factor * (d * d) / divisor * slope
            reach = math.hypot(x - eye[0], y - eye[1]) * angle
            stretch = d * scale * slope
            value[0, j] = z[i]
            value[1, j] = blur * blur
            value[2, j] = reach * reach + stretch * stretch + mount
        while start < end:
            stop = start + 1
            while stop < end and value[0, stop] - value[0, stop - 1] <= gap:
                stop += 1
            part_column[found] = c
            for a in range(3):
                parts[a, found] = mean(value[a], start, stop)
            found += 1
            start = stop
    return found


@njit(cache=True)
def settle(column, height, anchor, lift, gate, out):
    """Offsets between settled ground and this view of it, where they are close to the last one."""
    found = 0
    for i in range(len(column)):
        best, chosen = np.inf, 0.0
        for a in anchor[column[i]]:
            offset = a - height[i]
            off = abs(offset - lift)
            if off <= gate and off < best:
                best, chosen = off, offset
        if best < np.inf:
            out[found] = chosen
            found += 1
    return found


@njit(cache=True)
def merge(column, parts, time_s, rules, state, matched):
    """Update the surface each part matches and store the others in the least useful layers."""
    low_gate, high_gate, drift, confirm, sightings = rules
    z, var, bias, seen, missed, time, anchor, withdrawn = state
    layers = z.shape[1]
    rank, fresh = np.empty(layers), np.empty(len(column) + 1, np.int64)
    layer = np.empty(len(column) + 1, np.int64)
    start = 0
    while start < len(column):
        c, end = column[start], start + 1
        while end < len(column) and column[end] == c:
            end += 1
        new = 0
        for i in range(start, end):
            best, layer[i] = np.inf, 0
            for k in range(layers):
                off = abs(z[c, k] - parts[0, i])
                if not withdrawn[c, k] and off < best:
                    best, layer[i] = off, k
            wide = 3 * math.sqrt(var[c, layer[i]] + parts[1, i])
            if best >= min(max(wide, low_gate), high_gate):
                fresh[new] = i
                new += 1
                layer[i] = -1
        for i in range(start, end):
            k = layer[i]
            if k < 0 or matched[c, k]:
                continue
            before = time_s - time[c, k]
            prior = var[c, k] + drift * before
            gain = prior / (prior + parts[1, i])
            z[c, k] += gain * (parts[0, i] - z[c, k])
            var[c, k], bias[c, k] = (1 - gain) * prior, parts[2, i]
            seen[c, k] += 1
            missed[c, k], time[c, k], matched[c, k] = 0, time_s, True
            if seen[c, k] == sightings and np.isnan(anchor[c, k]):
                anchor[c, k] = z[c, k]
        if new:
            for k in range(layers):
                rank[k] = (
                    time[c, k] - 1e3 * (seen[c, k] < confirm) - 1e6 * withdrawn[c, k]
                )
                if matched[c, k]:
                    rank[k] = np.inf
                if np.isnan(z[c, k]):
                    rank[k] = -1e9
        for i in fresh[: min(new, layers)]:
            k = 0
            for j in range(1, layers):
                if rank[j] < rank[k]:
                    k = j
            if rank[k] == np.inf:
                break
            z[c, k], var[c, k], bias[c, k] = parts[0, i], parts[1, i], parts[2, i]
            seen[c, k], missed[c, k], time[c, k] = 1, 0, time_s
            withdrawn[c, k], anchor[c, k] = False, np.nan
            matched[c, k], rank[k] = True, np.inf
        start = end


@njit(cache=True)
def pierced(z, matched, half, cell, n, depth, matrix, pose, blur, out):
    """List the surfaces the camera sees through. A negative count means one was too close to call.

    blur turns the square of a range into the depth error that still counts as a hit.
    """
    found = close = 0
    height, width = depth.shape
    ex, ey, ez = pose[0, 3], pose[1, 3], pose[2, 3]
    for c in range(len(z)):
        for k in range(z.shape[1]):
            if np.isnan(z[c, k]) or matched[c, k]:
                continue
            x = (c // n + 0.5) * cell - half - ex
            y = (c % n + 0.5) * cell - half - ey
            t = z[c, k] - ez
            ahead = x * pose[0, 2] + y * pose[1, 2] + t * pose[2, 2]
            if ahead <= 0.1 + SLACK:
                close += ahead > 0.1 - SLACK
                continue
            u = (x * pose[0, 0] + y * pose[1, 0] + t * pose[2, 0]) / ahead
            v = (x * pose[0, 1] + y * pose[1, 1] + t * pose[2, 1]) / ahead
            u = u * matrix[0, 0] + matrix[0, 2]
            v = v * matrix[1, 1] + matrix[1, 2]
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
                    out[found] = c * z.shape[1] + k
                    found += 1
    return -1 if close else found


@njit(cache=True)
def drop(index, misses, state):
    """Count a miss for each listed surface and forget those missed too often."""
    z, _, _, seen, missed, _, anchor, withdrawn = state
    for i in index:
        c, k = divmod(i, z.shape[1])
        missed[c, k] += 1
        if missed[c, k] >= misses:
            z[c, k], anchor[c, k] = np.nan, np.nan
            seen[c, k], withdrawn[c, k] = 0, False


@njit(cache=True)
def _top(c, state, confirm):
    """Trust and layer of the highest confirmed surface, current before withdrawn, else (0, 0)."""
    z, seen, withdrawn = state[0], state[3], state[7]
    trust, layer = 0, 0
    for k in range(z.shape[1]):
        if np.isnan(z[c, k]) or seen[c, k] < confirm:
            continue
        now = 2 if withdrawn[c, k] else 1
        if not trust or now < trust or (now == trust and z[c, k] > z[c, layer]):
            trust, layer = now, k
    return trust, layer


@njit(cache=True)
def view(column, state, confirm, trust, out):
    """Trust, height, variance, sigma and last sighting of each column. NaN where unknown."""
    z, var, bias, time = state[0], state[1], state[2], state[5]
    for i in range(len(column)):
        c = column[i]
        trust[i], k = _top(c, state, confirm)
        if trust[i]:
            out[0, i], out[1, i] = z[c, k], var[c, k]
            out[2, i], out[3, i] = math.sqrt(var[c, k] + bias[c, k]), time[c, k]
        else:
            out[:, i] = np.nan


@njit(cache=True)
def lowered(points, lift, grid, limits, state, confirm, column):
    """Columns under the tool, those in contact first. Give the number in contact and in all."""
    half, cell, n = grid
    clear, unknown = limits
    touching = held = 0
    for i in range(len(points)):
        a = math.floor((points[i, 0] + half) / cell)
        b = math.floor((points[i, 1] + half) / cell)
        if not (0 <= a < n and 0 <= b < n):
            continue
        c = int(a) * n + int(b)
        low = points[i, 2] + lift
        trust, k = _top(c, state, confirm)
        column[held] = c
        if low < (state[0][c, k] + clear if trust else unknown):
            column[held], column[touching] = column[touching], c
            touching += 1
        held += 1
    return touching, held


@njit(cache=True)
def withdraw(column, reach, n, state):
    """Withdraw every surface within reach cells of these columns and forget their anchors."""
    z, anchor, withdrawn = state[0], state[6], state[7]
    used, done = np.zeros(n * n, np.bool_), np.zeros(n * n, np.bool_)
    for c in column:
        if used[c]:
            continue
        used[c] = True
        x, y = divmod(c, n)
        for a in range(max(-reach, -x), min(reach, n - 1 - x) + 1):
            wide, row = int(math.sqrt(reach * reach - a * a)), (x + a) * n
            for at in range(row + max(y - wide, 0), row + min(y + wide, n - 1) + 1):
                if done[at]:
                    continue
                done[at] = True
                for k in range(z.shape[1]):
                    withdrawn[at, k] |= not np.isnan(z[at, k])
                    anchor[at, k] = np.nan
