"""Compiled loops of the onboard map. Numba compiles them on first use and keeps them on disk.

Every value that reaches the map is rounded as the array operation it names would round it.
A yes or no that lies within SLACK of its limit is reported instead of decided.
"""

import math

import numpy as np
from numba import njit, types
from numba.extending import intrinsic

SLACK = 1e-9
TILE, SHORT, BINS = 8, 8, 512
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
PART = np.dtype([("z", "f8"), ("noise", "f8"), ("bias", "f8"), ("column", "i8")])


@intrinsic
def _fma(typing, a, b, c):
    """a * b + c rounded once."""

    def build(context, builder, signature, args):
        return builder.fma(*args)

    return types.float64(types.float64, types.float64, types.float64), build


@njit(cache=True, error_model="numpy")
def metres(image, depth, near, far):
    """Fill depth in metres, NaN without a return, and the nearest and farthest per tile."""
    height, width = image.shape
    low, high = np.empty(width, np.uint16), np.empty(width, np.uint16)
    for r in range(height):
        row, out = image[r], depth[r]
        for c in range(width):
            out[c] = row[c] / 1000 if row[c] > 0 else np.nan
        if r % TILE == 0:
            low[:], high[:] = 65535, 0
        for c in range(width):
            low[c] = min(low[c], np.uint16(row[c] - 1))
            high[c] = max(high[c], row[c])
        if r % TILE == TILE - 1 or r == height - 1:
            for left in range(0, width, TILE):
                a, b = 65535, 0
                for c in range(left, min(left + TILE, width)):
                    a, b = min(a, int(low[c])), max(b, int(high[c]))
                near[r // TILE, left // TILE] = (a + 1) / 1000
                far[r // TILE, left // TILE] = b / 1000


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
def hide(depth, near, far, across, down, matrix, view, boxes, machine, unsure):
    """Mark the pixels whose return lies inside a box.

    view is the turn and position of the camera. boxes hold the index of each geometry, the
    position and turn of all of them, and each box's middle and half size in its geometry's frame.
    """
    turn, position = view
    index, places, turns, middles, halves = boxes
    focal, middle = (matrix[0, 0], matrix[1, 1]), (matrix[0, 2], matrix[1, 2])
    size, sides, corner = (depth.shape[1], depth.shape[0]), np.empty((3, 3)), np.empty((8, 3))
    m, centre = np.empty((3, 3)), np.empty(3)
    nearest, farthest = near.min(), far.max()
    for k in range(len(index)):
        g, h = index[k], halves[k]
        for a in range(3):
            centre[a] = 0.0
            for b in range(3):
                m[a, b] = 0.0
                for c in range(3):
                    m[a, b] += turn[c, a] * turns[g, 3 * c + b]
                centre[a] += turn[b, a] * (places[g, b] - position[b])
        for a in range(3):
            for b in range(3):
                centre[a] += m[a, b] * middles[k, b]
        for a in range(3):
            for b in range(3):
                sides[a, b] = m[a, b] * (h[b] + 2 * SLACK)
        reach = abs(sides[2, 0]) + abs(sides[2, 1]) + abs(sides[2, 2])
        unsure[k] = False
        front, back = centre[2] - reach, centre[2] + reach
        if front > farthest or back < nearest:
            continue
        clip = nearest * (1 - 1e-9)
        left, right, top, bottom = _span(centre, sides, clip, focal, middle, size, corner)
        c0, c1, c2 = centre
        o0 = c0 * m[0, 0] + c1 * m[1, 0] + c2 * m[2, 0]
        o1 = c0 * m[0, 1] + c1 * m[1, 1] + c2 * m[2, 1]
        o2 = c0 * m[0, 2] + c1 * m[1, 2] + c2 * m[2, 2]
        m00, m01, m02 = m[0, 0], m[0, 1], m[0, 2]
        h0, h1, h2 = h[0], h[1], h[2]
        close = 0
        for i in range(top // TILE, (bottom + TILE - 1) // TILE):
            first, end = size[0], 0
            for j in range(left // TILE, (right + TILE - 1) // TILE):
                if near[i, j] <= back and far[i, j] >= front:
                    first, end = min(first, j * TILE), min(j * TILE + TILE, size[0])
            if first >= end:
                continue
            for r in range(i * TILE, min(i * TILE + TILE, size[1])):
                y = down[r]
                s0 = y * m[1, 0] + m[2, 0]
                s1 = y * m[1, 1] + m[2, 1]
                s2 = y * m[1, 2] + m[2, 2]
                row, own, along = depth[r, first:end], machine[r, first:end], across[first:end]
                for c in range(end - first):
                    d, x = row[c], along[c]
                    a0 = abs((x * m00 + s0) * d - o0) - h0
                    a1 = abs((x * m01 + s1) * d - o1) - h1
                    a2 = abs((x * m02 + s2) * d - o2) - h2
                    inner = (a0 < -SLACK) & (a1 < -SLACK) & (a2 < -SLACK)
                    outer = (a0 <= SLACK) & (a1 <= SLACK) & (a2 <= SLACK)
                    own[c] |= inner
                    close += outer & ~inner
        unsure[k] = close > 0


@njit(cache=True, error_model="numpy")
def locate(depth, machine, across, down, pose, plan, errors, column, z, noise, bias):
    """Column, height, noise and calibration allowance of every return.

    The column is -1 for the machine, a missing return and anything off the map. A direction is
    turned into the map frame with the fused steps of the usual matrix product.
    """
    half, cell, n, _ = plan
    factor, divisor, angle, scale, mount = errors
    height, width = depth.shape
    e0, e1, e2 = pose[0, 3], pose[1, 3], pose[2, 3]
    p01, p11, p21 = pose[0, 1], pose[1, 1], pose[2, 1]
    p02, p12, p22 = pose[0, 2], pose[1, 2], pose[2, 2]
    s0, s1, s2 = across * pose[0, 0], across * pose[1, 0], across * pose[2, 0]
    for r in range(height):
        row, own, v = depth[r], machine[r], down[r]
        at, high = column[r * width : (r + 1) * width], z[r * width : (r + 1) * width]
        rough, off = noise[r * width : (r + 1) * width], bias[r * width : (r + 1) * width]
        for i in range(width):
            d = row[i]
            rise = _fma(1.0, p22, _fma(v, p21, s2[i]))
            x = _fma(1.0, p02, _fma(v, p01, s0[i])) * d + e0
            y = _fma(1.0, p12, _fma(v, p11, s1[i])) * d + e1
            a, b = np.floor((x + half) / cell), np.floor((y + half) / cell)
            inside = (a >= 0) & (a < n) & (b >= 0) & (b < n) & ~own[i]
            at[i] = np.int32(a * n + b if inside else -1.0)
            high[i] = rise * d + e2
            slope, x, y = abs(rise), x - e0, y - e1
            blur, reach = factor * (d * d) / divisor * slope, np.sqrt(x * x + y * y) * angle
            stretch = d * scale * slope
            rough[i], off[i] = blur * blur, reach * reach + stretch * stretch + mount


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
    """The mean of a longer run, bit for bit np.add.reduceat over its length."""
    return (a[low] + _pairwise(a, low + 1, high)) / (high - low)


@njit(cache=True)
def surfaces(column, z, noise, bias, gap, head, after, touched, run, parts):
    """Gather the returns of each column, split them at height gaps and average every part.

    Give the number of parts. They come column by column, lowest first, and equal heights keep
    their order. head is -1 for every column before and after.
    """
    held = 0
    for i in range(len(column) - 1, -1, -1):
        c = column[i]
        if c >= 0:
            touched[held] = c
            held += head[c] < 0
            after[i] = head[c]
            head[c] = i
    found = 0
    heights, noises, biases = run[0], run[1], run[2]
    height, who = np.empty(SHORT), np.empty(SHORT, np.int32)
    for k in range(held):
        c = touched[k]
        i = head[c]
        head[c] = -1
        j = after[i]
        part = parts[found]
        if j < 0:
            part.column, part.z, part.noise, part.bias = c, z[i], noise[i], bias[i]
            found += 1
            continue
        if after[j] < 0 and abs(z[i] - z[j]) <= gap:
            part.column, part.z = c, (z[i] + z[j]) / 2
            part.noise, part.bias = (noise[i] + noise[j]) / 2, (bias[i] + bias[j]) / 2
            found += 1
            continue
        count = 0
        while i >= 0 and count < SHORT:
            height[count], who[count] = z[i], i
            count += 1
            i = after[i]
        for a in range(count):
            at, own = 0, height[a]
            for b in range(a):
                at += height[b] <= own
            for b in range(a + 1, count):
                at += height[b] < own
            heights[at], noises[at], biases[at] = own, noise[who[a]], bias[who[a]]
        while i >= 0:
            heights[count], noises[count], biases[count] = z[i], noise[i], bias[i]
            count += 1
            i = after[i]
        if count > SHORT:
            order = np.argsort(heights[:count], kind="mergesort")
            for a in range(3):
                run[a, :count] = run[a, :count][order]
        start = 0
        while start < count:
            stop = start + 1
            while stop < count and heights[stop] - heights[stop - 1] <= gap:
                stop += 1
            part = parts[found]
            part.column, size = c, stop - start
            if size > TILE:
                part.z = _mean(heights, start, stop)
                part.noise = _mean(noises, start, stop)
                part.bias = _mean(biases, start, stop)
            else:
                rest = rough = off = -0.0
                for a in range(start + 1, stop):
                    rest += heights[a]
                    rough += noises[a]
                    off += biases[a]
                part.z = (heights[start] + rest) / size
                part.noise = (noises[start] + rough) / size
                part.bias = (biases[start] + off) / size
            found += 1
            start = stop
    return found


@njit(cache=True, error_model="numpy")
def settle(parts, state, held, lift, gate, enough, out):
    """Median offset between settled ground and this view of it, near the last one.

    Give the last one back when fewer than enough places agree. The offsets are counted into bins
    so that only those next to the median need sorting.
    """
    found = 0
    for i in range(len(parts)):
        c, height = parts[i].column, parts[i].z
        best, chosen, k = np.inf, 0.0, 0
        while held[c] >> k:
            offset = state[k, c].anchor - height
            off = abs(offset - lift)
            if off <= gate and off < best:
                best, chosen = off, offset
            k += 1
        out[found] = chosen
        found += best < np.inf
    if found < enough:
        return lift
    low, scale = lift - gate, BINS / (2 * gate)
    share = np.zeros(BINS, np.int64)
    for i in range(found):
        share[min(max(int((out[i] - low) * scale), 0), BINS - 1)] += 1
    below, a = 0, 0
    while below + share[a] <= (found - 1) // 2:
        below += share[a]
        a += 1
    b, upto = a, below + share[a]
    while upto <= found // 2:
        b += 1
        upto += share[b]
    kept = 0
    for i in range(found):
        if a <= min(max(int((out[i] - low) * scale), 0), BINS - 1) <= b:
            out[kept] = out[i]
            kept += 1
    near = np.sort(out[:kept])
    return (near[(found - 1) // 2 - below] + near[found // 2 - below]) / 2


@njit(cache=True, error_model="numpy")
def merge(parts, lift, spread, time_s, rules, state, held, matched, span):
    """Update the surface each part matches and store the others in the least useful layers.

    A bit per layer in held marks the surfaces a column has and in matched those of this view.
    span keeps the range of all heights.
    """
    low_gate, high_gate, drift, confirm, sightings = rules
    layers = len(state)
    rank, fresh = np.empty(layers), np.empty(len(parts) + 1, np.int64)
    layer = np.empty(len(parts) + 1, np.int64)
    lowest, highest = span[0], span[1]
    start = 0
    while start < len(parts):
        c, end = parts[start].column, start + 1
        while end < len(parts) and parts[end].column == c:
            end += 1
        new = taken = 0
        for i in range(start, end):
            height, noise = parts[i].z + lift, parts[i].noise + spread
            parts[i].z, parts[i].noise = height, noise
            lowest, highest = min(lowest, height), max(highest, height)
            best, chosen, k = np.inf, 0, 0
            while held[c] >> k:
                off = abs(state[k, c].z - height)
                if off < best and not state[k, c].withdrawn:
                    best, chosen = off, k
                k += 1
            layer[i] = chosen
            if best >= low_gate and best >= min(
                max(3 * math.sqrt(state[chosen, c].var + noise), low_gate), high_gate
            ):
                fresh[new] = i
                new += 1
                layer[i] = -1
        for i in range(start, end):
            k = layer[i]
            if k < 0 or taken >> k & 1:
                continue
            cell, part = state[k, c], parts[i]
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
                cell = state[k, c]
                rank[k] = cell.time - 1e3 * (cell.seen < confirm) - 1e6 * cell.withdrawn
                if taken >> k & 1:
                    rank[k] = np.inf
                if not held[c] >> k & 1:
                    rank[k] = -1e9
        for i in fresh[: min(new, layers)]:
            k = 0
            for j in range(1, layers):
                if rank[j] < rank[k]:
                    k = j
            if rank[k] == np.inf:
                break
            cell, part = state[k, c], parts[i]
            cell.z, cell.var, cell.bias = part.z, part.noise, part.bias
            cell.seen, cell.missed, cell.time = 1, 0, time_s
            cell.withdrawn, cell.anchor = False, np.nan
            taken, rank[k] = taken | 1 << k, np.inf
        matched[c] = taken
        held[c] |= taken
        start = end
    span[0], span[1] = lowest, highest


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
def pierced(state, held, matched, span, plan, depth, matrix, pose, blur, work, out):
    """List the surfaces the camera sees through. A negative count means one was too close to call.

    blur turns the square of a range into the depth error that still counts as a hit. Only the
    stretch of each row of columns that the view can reach at any height in span is read.
    """
    half, cell, n, _ = plan
    found = close = 0
    height, width = depth.shape
    ex, ey, ez = pose[0, 3], pose[1, 3], pose[2, 3]
    fx, fy, cx, cy = matrix[0, 0], matrix[1, 1], matrix[0, 2], matrix[1, 2]
    side, edge = np.empty((5, 3)), np.empty(5)
    for a in range(3):
        side[0, a] = pose[a, 2]
        side[1, a] = fx * pose[a, 0] + (cx + 1) * pose[a, 2]
        side[2, a] = (width + 1 - cx) * pose[a, 2] - fx * pose[a, 0]
        side[3, a] = fy * pose[a, 1] + (cy + 1) * pose[a, 2]
        side[4, a] = (height + 1 - cy) * pose[a, 2] - fy * pose[a, 1]
    for i in range(5):
        edge[i] = max(side[i, 2] * (span[0] - ez), side[i, 2] * (span[1] - ez))
    p10, p11, p12 = pose[1, 0], pose[1, 1], pose[1, 2]
    p20, p21, p22 = pose[2, 0], pose[2, 1], pose[2, 2]
    ys, ts, ahead, us, vs = work[0], work[1], work[2], work[3], work[4]
    for row in range(n):
        x = (row + 0.5) * cell - half - ex
        low, high = -half - ey, half - ey
        for i in range(5):
            low, high = _limit(side[i, 0], x, edge[i], low, high, side[i, 1])
        if low > high:
            continue
        begin = row * n + max(int(math.floor((low + ey + half) / cell)) - 1, 0)
        end = row * n + min(int(math.floor((high + ey + half) / cell)) + 2, n)
        count = 0
        for c in range(begin, end):
            left, k = held[c] & ~matched[c], 0
            while left >> k:
                if left >> k & 1:
                    ys[count] = (c - row * n + 0.5) * cell - half - ey
                    ts[count] = state[k, c].z - ez
                    out[found + count] = k * n * n + c
                    count += 1
                k += 1
        x0, x1, x2 = x * pose[0, 0], x * pose[0, 1], x * pose[0, 2]
        for i in range(count):
            y, t = ys[i], ts[i]
            w = x2 + y * p12 + t * p22
            scale = 1 / w
            ahead[i] = w
            us[i] = (x0 + y * p10 + t * p20) * scale * fx + cx
            vs[i] = (x1 + y * p11 + t * p21) * scale * fy + cy
        first = found
        for i in range(count):
            w, u, v = ahead[i], us[i], vs[i]
            if w <= 0.1 + SLACK:
                close += w > 0.1 - SLACK
                continue
            if not (-1 < u < width + 1 and -1 < v < height + 1):
                continue
            a, b = int(u + 1) - 1, int(v + 1) - 1
            u, v = u - a, v - b
            if not (SLACK < u < 1 - SLACK and SLACK < v < 1 - SLACK):
                close += 1
                continue
            if 0 <= a < width and 0 <= b < height:
                beyond = depth[b, a] - w - max(0.05, blur * w * w)
                close += abs(beyond) <= SLACK
                if beyond > 0:
                    out[found] = out[first + i]
                    found += 1
    return -1 if close else found


@njit(cache=True)
def drop(index, misses, state, held):
    """Count a miss for each listed surface and forget those missed too often."""
    for i in index:
        k, c = i // state.shape[1], i % state.shape[1]
        cell = state[k, c]
        cell.missed += 1
        if cell.missed >= misses:
            cell.z = cell.anchor = np.nan
            cell.seen, cell.withdrawn = 0, False
            held[c] &= ~(1 << k)


@njit(cache=True)
def _top(c, state, held, confirm):
    """Trust and layer of the highest confirmed surface, current before withdrawn, else (0, 0)."""
    trust = layer = k = 0
    while held[c] >> k:
        cell = state[k, c]
        if held[c] >> k & 1 and cell.seen >= confirm:
            now = 2 if cell.withdrawn else 1
            if not trust or now < trust or (now == trust and cell.z > state[layer, c].z):
                trust, layer = now, k
        k += 1
    return trust, layer


@njit(cache=True)
def view(column, state, held, confirm, trust, height, variance, sigma, seen_s):
    """Trust, height, variance, sigma and last sighting of each column. NaN where unknown.

    No columns stand for all of them in order.
    """
    for out in (height, variance, sigma, seen_s):
        out[:] = np.nan
    trust[:] = 0
    for i in range(len(trust)):
        c = column[i] if len(column) else i
        if not held[c]:
            continue
        trust[i], k = _top(c, state, held, confirm)
        if trust[i]:
            cell = state[k, c]
            height[i], variance[i], seen_s[i] = cell.z, cell.var, cell.time
            sigma[i] = math.sqrt(cell.var + cell.bias)


@njit(cache=True, error_model="numpy")
def lowered(points, lift, plan, limits, state, held, confirm, column):
    """Columns under the tool, those in contact first. Give the number in contact and in all."""
    half, cell, n, _ = plan
    clear, unknown = limits
    touching = under = 0
    for i in range(len(points)):
        a = math.floor((points[i, 0] + half) / cell)
        b = math.floor((points[i, 1] + half) / cell)
        if not (0 <= a < n and 0 <= b < n):
            continue
        c = int(a) * n + int(b)
        low = points[i, 2] + lift
        trust, k = _top(c, state, held, confirm)
        column[under] = c
        if low < (state[k, c].z + clear if trust else unknown):
            column[under], column[touching] = column[touching], c
            touching += 1
        under += 1
    return touching, under


@njit(cache=True)
def withdraw(column, reach, n, state, held):
    """Withdraw every surface within reach cells of these columns and forget their anchors."""
    if not len(column):
        return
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
                c, k = x * n + y, 0
                while held[c] >> k:
                    if held[c] >> k & 1:
                        state[k, c].withdrawn, state[k, c].anchor = True, np.nan
                    k += 1
