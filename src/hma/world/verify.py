"""Replay recorded states from an arbitrary trial or the two-pass reference, without a window."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np

from hma.world import scoring
from hma.world.dig import FPS, Dig, schedule
from hma.world.drive import RADIUS
from hma.world.recording import read_provenance

_SETTLED_KG = 0.001
_RUNNERS = ("bucket_runner_1", "bucket_runner_2", "bucket_runner_3")
_HALF_LIP_M = 0.425
_TIE_M = 2e-6
_CHATTER_M = 1e-3
_ABOVE_SOIL_M = 0.01
_SAMPLES = 16
_SPIN_RAD_S = 0.01
_SPILL_POINT = (-0.05, 0.0, 1.07)
_SPILL_SIDE_M = 0.485
_SPREAD_M = 0.30
_STRAY_KG = 0.05
_STRAY_TOTAL_KG = 1.0
_PUSH_M = 0.30 + 0.85 / 4
_YIELD_M = 0.025


def _ground(w):
    """The bed that steel and falling soil meet, and the width of its cells."""
    h = w.height if w.ground is None else w.ground
    return h, w._dx * len(w.height) / len(h)


def _buried(w):
    x, y, z = w.particles[:, :3].T
    h, dx = _ground(w)
    i, j = np.floor((np.array([x, y]) + 10) / dx).astype(int).clip(0, len(h) - 1)
    return (z < h[i, j] - dx).any()


def _overlap(w, name):
    geom = w.data.geom(name)
    mesh = w.model.mesh(w.model.geom(name).dataid[0])
    start = mesh.vertadr[0]
    vertices = w.model.mesh_vert[start : start + mesh.vertnum[0]]
    points = vertices @ geom.xmat.reshape(3, 3).T + geom.xpos
    h, dx = _ground(w)
    n = len(h)
    xy = points[:, :2] / dx + (n - 1) / 2
    if np.any((xy < -0.5) | (xy >= n - 0.5)):
        raise ValueError(f"{name} outside the bed at frame {w.index}")
    i, j = np.floor(xy + 0.5).astype(int).T
    nearest = h[i, j] - points[:, 2]
    xy = xy.clip(0, n - 1)
    i, j = np.minimum(xy.astype(int), n - 2).T
    u, v = xy.T - [i, j]
    low = (1 - u) * h[i, j] + u * h[i + 1, j]
    high = (1 - u) * h[i, j + 1] + u * h[i + 1, j + 1]
    depth = (1 - v) * low + v * high - points[:, 2]
    return nearest.max(), depth.max(), (depth > 0.05).mean()


def _exchange(w, frame, cells, net):
    if w._cut_offsets is None:
        return cells, net, None
    change = slice(*w._cut_offsets[frame : frame + 2])
    picked = w._cut_cells[change]
    ids = np.union1d(cells, picked)
    delta = np.zeros(len(ids))
    gross = np.zeros(len(ids))
    delta[np.searchsorted(ids, cells)] = net
    gross[np.searchsorted(ids, picked)] = w._cut_kg[change]
    return ids, delta, gross


def _centres(w, cells):
    return (np.column_stack(np.divmod(cells, len(w.height))) + 0.5) * w._dx - 10


def _landed_at_once(w, frame):
    """Side spill that left the lip and landed within the frame, so no packet records it."""
    before, after = (
        w._packets[slice(*w._packet_offsets[i : i + 2]), 3].sum() for i in (frame - 1, frame)
    )
    _, _, spill, dump = w._frames[frame, -12:-8] - w._frames[frame - 1, -12:-8]
    landed = before + spill + dump - after - _impacts(w, frame)[2].sum()
    return min(spill, max(0.0, landed - dump))


def _beside_lip(w, frame, points):
    """Whether side spill leaving the lip during the frame could have landed on each point."""
    d = mj.MjData(w.model)
    paths = []
    for row in w._frames[frame - 1 : frame + 1]:
        d.qpos[:] = row[: w.model.nq]
        mj.mj_fwdKinematics(w.model, d)
        turn = d.body("bucket").xmat.reshape(3, 3)
        paths.append((d.body("bucket").xpos + turn @ _SPILL_POINT, turn[:, 1].copy()))
    (a, p), (b, q) = paths
    reached = np.zeros(len(points), bool)
    for side in (-1, 1):
        start, end = a[:2] + side * _SPILL_SIDE_M * p[:2], b[:2] + side * _SPILL_SIDE_M * q[:2]
        along = end - start
        t = ((points - start) @ along / max(along @ along, 1e-12)).clip(0, 1)[:, None]
        offset = points - start - t * along
        outward = offset @ (side * (p + q)[:2] / 2)
        near = np.linalg.norm(offset, axis=1) < max(w._dx, _SPREAD_M)
        reached |= near & (outward > -max(0.75 * w._dx, 0.06))
    return reached


def _cut_source(w, tip):
    """Ground height at the cut, the removal seen there and more that landed spill could hide."""
    frame = w.index + 1
    hint = 0.0
    change = slice(w._offsets[frame], w._offsets[frame + 1])
    cells = w._cells[change]
    mass = w.height.ravel()[cells].astype(float) + w.compaction.ravel()[cells]
    net = (w._values[change].sum(axis=1, dtype=float) - mass) * w.soil.density * w._dx**2
    ids, net, gross = _exchange(w, frame, cells, net)
    xy = _centres(w, ids)
    local = np.linalg.norm(xy - tip[:2], axis=1) < 0.85
    loss = np.maximum(0, -net)
    supported = loss[local].sum()
    if gross is None:
        sources = local & (loss > 0)
    else:
        sources = local & (gross > 0)
        obscured = sources & (gross > loss)
        if obscured.any() and w._slots is not None:
            hidden = (gross - loss)[obscured]
            _, end, landed = _impacts(w, frame)
            covered = np.zeros(len(hidden), bool)
            if len(end):
                near = _near(end[:, :2], xy[obscured])
                covered = _near(xy[obscured], end[:, :2])
                supported += min(landed[near].sum(), hidden[covered].sum())
            direct = _landed_at_once(w, frame)
            if direct > 1e-8:
                beside = _beside_lip(w, frame, xy[obscured])
                left = hidden[covered | beside].sum() - (supported - loss[local].sum())
                hint = min(direct, hidden[beside].sum(), left)
        supported = min(supported, gross[sources].sum())
        hint = min(hint, gross[sources].sum() - supported)
    return w.height.ravel()[ids[sources]].max(initial=-2), supported, hint


def _lips(w, before=0):
    """Yield the lip's middle and direction in every frame, or as many seconds before its end."""
    m, d = w.model, mj.MjData(w.model)
    for row in w._frames:
        d.qpos[:] = row[: m.nq]
        mj.mj_integratePos(m, d.qpos, -row[m.nq : m.nq + m.nv], before)
        mj.mj_fwdKinematics(m, d)
        yield d.site("bucket_tip").xpos.copy(), d.body("bucket").xmat.reshape(3, 3)[:, 1].copy()


def _follow(path, lip, lag, picked):
    """Extend the lip path and return the stretches that can supply no more pickup.

    A pickup clears everything crossed before its frame. The cutter keeps a pending cut through a
    stop or a small reversal. This check is stricter on purpose and drops the claim once the lip
    stops moving forward, so a parked or lifted lip cannot use an old crossing.
    """
    path.append(lip)
    (a, p, *_), (b, q, *_), (c, *_) = path[-3:] if len(path) > 2 else [path[-1]] * 3
    onward = ((b - a)[:2] @ [p[1], -p[0]]) * ((c - b)[:2] @ [q[1], -q[0]]) > 0
    passed = []
    while len(path) > 2 and (
        not onward
        or (picked and len(path) > 3)
        or len(path) > 64
        or np.linalg.norm(path[1][0] - b) >= lag
    ):
        passed.append(path[:2])
        path.pop(0)
    return passed


def _beneath(lips, n, dx):
    """List the cells around the stretch swept between lip poses."""
    ends = np.array(
        [lip[0] + side * lip[1] for lip in lips for side in (-_HALF_LIP_M, _HALF_LIP_M)]
    )
    lo = np.floor(ends[:, :2].min(axis=0) / dx + n / 2).astype(int).clip(0, n - 1)
    hi = np.floor(ends[:, :2].max(axis=0) / dx + n / 2).astype(int).clip(0, n - 1)
    return (np.arange(lo[0], hi[0] + 1)[:, None] * n + np.arange(lo[1], hi[1] + 1)).ravel()


def _crossings(path, points, raised=(), reach=np.inf, count=_SAMPLES):
    """Find the lowest lip height over each point and when, by the cutter's own edge rules.

    Before the newest stretch, add the soil raised since and skip crossings out of reach.
    """
    floor, when = np.full((2, len(points)), np.inf)
    for i, ((a, p, *_), (b, q, *_)) in enumerate(zip(path[:-1], path[1:], strict=True)):
        start = (points - a[:2]) @ [p[1], -p[0]]
        end = (points - b[:2]) @ [q[1], -q[0]]
        swept = np.flatnonzero((start > _TIE_M) != (end > _TIE_M))
        t = (start[swept] / (start[swept] - end[swept])).clip(0, 1)[:, None]
        centre, across = a + t * (b - a), p + t * (q - p)
        norm = np.maximum((across[:, :2] ** 2).sum(axis=1), 1e-8)
        offset = ((points[swept] - centre[:, :2]) * across[:, :2]).sum(axis=1) / norm
        height = np.maximum(-2, centre[:, 2] + offset * across[:, 2])
        under = (offset >= -_HALF_LIP_M - _TIE_M) & (offset < _HALF_LIP_M - _TIE_M)
        if i < len(raised):
            height += np.maximum(0, raised[i][swept])
            under &= np.linalg.norm(centre - path[-2][0], axis=1) < reach
        swept = swept[under]
        floor[swept] = np.minimum(floor[swept], height[under])
        when[swept] = np.minimum(when[swept], i + t[under, 0])
    return floor.reshape(-1, count), when.reshape(-1, count)


def _standing_cuts(w, lips=None):
    """Yield whether soil the lip crossed was standing high enough to supply each frame's pickup.

    The bucket cuts 16 samples in each column or in each of its quadrants. Rebuild them from
    the lip path and the recorded pickup. Soil moved by anything else shifts a cell's samples
    together. Only samples in the newest stretch get the full height allowance. Pickup can lag, so
    an earlier crossing still supplies soil that stood there then, while the lip keeps moving
    forward and started the frame within a cell of it. After that, hold every sample it crossed to
    its height there, so a pickup recorded too small leaves nothing standing.
    The cutter last saw the lip one physics step before the frame ended. A slow lip chatters, so
    either pose may be the one that reached a sample. That pose rests on the recorded velocity, so
    ignore it more than 1 mm from the frame's end.
    A cell with more pickup than its samples or its depth of soil could supply explains nothing
    later. Rebuilt samples are not exact, so a few grams a frame may stay unexplained, up to a
    total for the whole recording. Recordings without pickup columns yield nothing.
    """
    if w._cut_offsets is None:
        return
    n, dx = len(w.height), w._dx
    k = np.arange(_SAMPLES)
    lattice = (np.column_stack((k, k % 4 * 4 + 3 - k // 4)) - (_SAMPLES - 1) / 2) * dx / _SAMPLES
    count = getattr(w, "_lip_samples", _SAMPLES)
    lag = dx
    if count == 4 * _SAMPLES:
        lag = dx / 2
        corners = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]]) * (dx / 4)
        lattice = (corners[:, None] + lattice / 2).reshape(-1, 2)
    height = np.zeros(n * n) if w.job is None else w.job.bed(dx).ravel().astype(float)
    compaction, mean, moved = np.zeros((3, n * n))
    samples = np.zeros((n * n, count))
    doubtful = np.zeros(n * n, bool)
    unexplained = 0.0

    def level(cells):
        top, old = height[cells, None], mean[cells, None]
        scale = np.divide(top + 2, old + 2, out=np.ones_like(top), where=top < old)
        return top + (samples[cells] - old) * scale

    def points(cells):
        centres = (np.column_stack(np.divmod(cells, n)) + 0.5 - n / 2) * dx
        return (centres[:, None] + lattice).reshape(-1, 2)

    def arrived(end, cells):
        under, before = end[2:4]
        at = np.searchsorted(under, cells).clip(max=len(under) - 1)
        return np.where(under[at] == cells, moved[cells] - before[at], 0).repeat(count)

    def swept(start, end, cells):
        return np.minimum(
            *(_crossings((start, lip), points(cells), count=count)[0] for lip in (end, end[4]))
        )

    path, picked = [], False
    ends, earlier = (_lips(w), _lips(w, 1 / w.hz)) if lips is None else (lips, lips)
    for frame, (lip, seen) in enumerate(zip(ends, earlier, strict=True)):
        for start, end in _follow(path, lip, lag, picked):
            cells, before = end[2:4]
            floor = swept(start, end, cells)
            local = level(cells)
            limit = floor + (moved[cells] - before)[:, None]
            high = local > limit + _ABOVE_SOIL_M
            held = high.any(axis=1)
            samples[cells[held]] = np.where(high, limit, local)[held]
            mean[cells[held]] = height[cells[held]]
        shift, turn = (np.linalg.norm(a - b) for a, b in zip(seen, lip, strict=True))
        seen = seen if shift + _HALF_LIP_M * turn < _CHATTER_M else lip
        start = path[-2:][0]
        under = _beneath((start, lip, seen), n, dx)
        path[-1] = *lip, under, moved[under], seen
        change = slice(*w._cut_offsets[frame : frame + 2])
        cells = w._cut_cells[change]
        supplied, picked = True, len(cells) > 0
        if picked:
            local = level(cells)
            above = height[cells] + 2
            strain = np.divide(compaction[cells], above, out=np.zeros_like(above), where=above > 0)
            unit = w.soil.density * dx**2 * (1 + strain) / count
            cut = w._cut_kg[change] / unit
            raised = [arrived(end, cells) for end in path[1:-1]]
            floor, when = _crossings(path, points(cells), raised, lag, count)
            newest = swept(start, path[-1], cells)
            floor = np.minimum(floor, newest)
            depth = np.maximum(0, local - floor)
            reach = np.maximum(
                depth + np.minimum(depth, _ABOVE_SOIL_M), local - newest + _ABOVE_SOIL_M
            )
            within = np.minimum(reach.sum(axis=1), above * count)
            stray = (np.maximum(0, cut - within) * unit).sum()
            if stray <= _STRAY_KG and unexplained + stray <= _STRAY_TOTAL_KG:
                unexplained += stray
            else:
                doubtful[cells] |= cut > within
            supplied = not doubtful[cells].any()
            order = np.argsort(when, axis=1, kind="stable")
            depth = np.take_along_axis(depth, order, axis=1)
            taken = np.clip(cut[:, None] - (depth.cumsum(axis=1) - depth), 0, depth)
            left = np.take_along_axis(local, order, axis=1) - taken
            np.put_along_axis(local, order, left, axis=1)
            samples[cells], mean[cells] = local, height[cells] - taken.mean(axis=1)
            moved[cells] += cut / count
        change = slice(*w._offsets[frame : frame + 2])
        cells = w._cells[change]
        moved[cells] += w._values[change, 0] - height[cells]
        height[cells], compaction[cells] = w._values[change].T
        yield supplied


def _supplied(cuts, frame):
    return next((supplied for i, supplied in cuts if i == frame), False)


def _cut_faults(source, cut, tip_z, cuts, frame):
    """Name what is wrong with a frame's cut.

    Spill that landed at once may explain a loss that cannot be seen, but only where soil the lip
    crossed could supply the pickup.
    """
    surface, seen, hidden = source
    above = tip_z > surface + _ABOVE_SOIL_M
    short = seen + 1e-5 < 0.9 * cut
    supplied = not (above or short) or _supplied(cuts, frame)
    if above and not supplied:
        yield f"Cut above soil at frame {frame}"
    if short and (not supplied or seen + hidden + 1e-5 < 0.9 * cut):
        yield f"Cut away from bucket at frame {frame}"


def _pass(w, number, failures):
    w.step(w._stages.index(f"Enter {number}") - w.index)
    before = w.earthwork()
    tip = w.data.site("bucket_tip").xpos
    entry = None
    cuts = enumerate(_standing_cuts(w))
    steel = {
        name: dict(
            nearest_m=0.0,
            nearest_frame=None,
            depth_m=0.0,
            depth_frame=None,
            vertex_fraction_over_50mm=0.0,
        )
        for name in (*_RUNNERS, "bucket_shell", "bucket_cheek_1", "bucket_cheek_2")
    }
    while w.index < w._stages.index(f"Swing {number}"):
        previous = tip.copy()
        cut = w._frames[w.index + 1, -12] - w.inventory[0]
        if cut > 1e-8:
            source = _cut_source(w, previous)
        w.step()
        if w.airborne > 0 and _buried(w):
            failures.append(f"Airborne material underground at frame {w.index}")
        if cut > 1e-8:
            failures.extend(_cut_faults(source, cut, min(tip[2], previous[2]), cuts, w.index))
        travel = tip - previous
        axis = w.data.body("bucket").xmat.reshape(3, 3) @ [0.134, 0, 0.124]
        if entry is None and w.inventory[0] > before["cut_kg"]:
            scale = np.linalg.norm(axis) * np.linalg.norm(travel)
            entry = np.degrees(np.arccos(np.clip(axis @ travel / scale, -1, 1))) if scale else 180
        if w.stage.startswith("Cut") and axis @ travel <= 0:
            failures.append(f"Backward draw at frame {w.index}")
        for name, peak in steel.items():
            nearest, depth, fraction = _overlap(w, name)
            if nearest > peak["nearest_m"]:
                peak.update(nearest_m=nearest, nearest_frame=w.index)
            if depth > peak["depth_m"]:
                peak.update(depth_m=depth, depth_frame=w.index, vertex_fraction_over_50mm=fraction)
    if entry is None or entry > 35:
        failures.append(f"Pass {number} missing or misaligned entry")
    if any(steel[name]["nearest_m"] > 0.05 for name in _RUNNERS):
        failures.append(f"Pass {number} underside exceeds 50 mm")
    held = w.inventory[1]
    swing = w._frames[w.index + 1 : w._stages.index(f"Tip {number}") + 1]
    if not np.isclose(np.median(swing[:, -1]), held * w.model.opt.gravity[2], rtol=0.05, atol=1):
        failures.append(f"Pass {number} swing force disagrees with carried weight")
    start_release = w.inventory[3]
    start_pile = w.earthwork()["delivered_kg"]
    peak_air = 0.0
    while w.index < w._stages.index(f"Return {number}"):
        previous_release = w.inventory[3]
        w.step()
        peak_air = max(peak_air, w.airborne)
        new_mass = w.inventory[3] - previous_release
        if new_mass > 0:
            if tip[1] <= 2:
                failures.append(f"Missing swing to receiving area at frame {w.index}")
            close = np.linalg.norm(w.particles[:, :3] - tip, axis=1) < 0.6
            if w.particles[close, 3].sum() + 1e-6 < new_mass:
                failures.append(f"Release away from bucket at frame {w.index}")
        if w.stage.startswith("Swing") and abs(w.inventory[1] - held) > 0.1:
            failures.append(f"Load changed in swing at frame {w.index}")
        if w.airborne > 0:
            if _buried(w):
                failures.append(f"Airborne material underground at frame {w.index}")
            pile = w.earthwork()["delivered_kg"] - start_pile
            emitted = w.inventory[3] - start_release
            if abs(pile + w.airborne - emitted) > max(0.1, 0.001 * emitted):
                failures.append(f"Delivery and flight disagree at frame {w.index}")
    after = w.earthwork()
    landed = after["delivered_kg"] - before["delivered_kg"]
    released = after["released_kg"] - before["released_kg"]
    if w.soil.adhesion == 0 and abs(landed - held) > max(0.1, 0.001 * held):
        failures.append(f"Pass {number} did not empty into the receiving area")
    if min(held - before["carried_kg"], peak_air, landed) <= 0.1 or w.airborne > 0.1:
        failures.append(f"Pass {number} missing pickup, flight or landing")
    if abs(landed - released) > max(0.1, 0.001 * released):
        failures.append(f"Pass {number} release did not reach the receiving area")
    return {
        "entry_degrees": entry,
        "carry_kg": held,
        "peak_airborne_kg": peak_air,
        "delivery_kg": landed,
        "steel": steel,
    }


def _impacts(w, frame):
    p, q, r = w._packet_offsets[frame - 1 : frame + 2]
    gone = ~np.isin(w._slots[p:q], w._slots[q:r], assume_unique=True)
    start = w._packets[p:q, :3][gone]
    end = start + (w._velocity[p:q][gone] - [0, 0, 4.905 / FPS]) / FPS
    return start, end, w._packets[p:q, 3][gone]


def _near(points, targets):
    local = np.zeros(len(points), bool)
    for offset in range(0, len(points), 4096):
        patch = points[offset : offset + 4096]
        for batch in np.array_split(targets, 1 + len(targets) // 64):
            local[offset : offset + len(patch)] |= np.any(
                np.sum((patch[:, None, :] - batch) ** 2, axis=2) <= 0.85**2, axis=1
            )
    return local


def _lay(w, ground, cells, heights, *, save=False):
    """Give changed columns their heights, or those of their contact cells."""
    n = len(w.height)
    side = len(ground) // n
    row, col = np.divmod(cells, n)
    columns = ground.reshape(n, side, n, side)
    previous = columns[row, :, col] if save else None
    columns[row, :, col] = heights.reshape(-1, side, side)
    return previous


def _crossed_cells(start, end, dx, n):
    """Split each horizontal flight at grid lines and bound its height in each crossed cell.

    The chord lies below a ballistic trajectory, so its lower endpoint on each interval
    is a conservative lower bound. Include both endpoints for hits on cell boundaries.
    """
    a, b = (start[:, :2] + 10) / dx, (end[:, :2] + 10) / dx
    lower = np.floor(np.minimum(a, b)).astype(int).clip(0, n - 1)
    upper = np.floor(np.maximum(a, b)).astype(int).clip(0, n - 1)
    times = [np.zeros((len(a), 2)), np.ones((len(a), 2))]
    for axis in (0, 1):
        count = upper[:, axis] - lower[:, axis]
        lines = np.arange(1, count.max() + 1)
        offset = lower[:, axis, None] + lines - a[:, axis, None]
        step = (b - a)[:, axis, None]
        mask = lines <= count[:, None]
        times.append(np.divide(offset, step, out=np.ones_like(offset), where=mask))
    t = np.sort(np.column_stack(times).clip(0, 1), axis=1)
    z = start[:, 2, None] + t * (end - start)[:, 2, None]
    mid = 0.5 * (t[:, 1:] + t[:, :-1])
    xy = a[:, None] + mid[:, :, None] * (b - a)[:, None]
    i, j = np.floor(xy).astype(int).clip(0, n - 1).transpose(2, 0, 1)
    return i, j, np.minimum(z[:, :-1], z[:, 1:])


def _landing(w, frame, ground, cells, heights, impacts, exchange, failures):
    """Check vanished slots against the ground before and after the recorded interval."""
    start, end, landed = impacts
    if not len(end):
        return None
    dx = w._dx * len(w.height) / len(ground)
    lo = np.minimum(start, end)[:, :2]
    hi = np.maximum(start, end)[:, :2]
    x, y, low = _crossed_cells(start, end, dx, len(ground))
    top = ground[x, y]
    previous = _lay(w, ground, cells, heights, save=True)
    top = np.maximum(top, ground[x, y])
    _lay(w, ground, cells, previous)
    if np.any(np.all(low > top + dx, axis=1)):
        failures.append(f"Packet disappeared above ground at frame {frame}")
    ids, net, gross = exchange
    local = _near(_centres(w, ids), end[:, :2])
    deposit = net if gross is None else net + gross
    if np.maximum(0, deposit[local]).sum() + 1e-5 < 0.9 * landed.sum():
        failures.append(f"Landing away from deposit at frame {frame}")
    return lo.min(axis=0), hi.max(axis=0)


def _surroundings(w, ground, x, y, reach):
    """The lowest and highest contact cell near each column, and whether any stand above repose."""
    k = len(ground) // len(w.height)
    span = np.arange(-reach * k, (reach + 1) * k)
    rows = (x[:, None] * k + span).clip(0, len(ground) - 1)
    cols = (y[:, None] * k + span).clip(0, len(ground) - 1)
    near = ground[rows[:, :, None], cols[:, None, :]]
    steep = np.maximum(
        abs(np.diff(near, axis=1)).max(axis=(1, 2)), abs(np.diff(near, axis=2)).max(axis=(1, 2))
    )
    repose = w._dx / k * w.soil.friction / np.sqrt(2) - 1e-6
    return near.min(axis=(1, 2)), near.max(axis=(1, 2)), steep >= repose


def _slid(w, ground, x, y, after, reach):
    """Whether contact cells above repose nearby explain what changed within these columns."""
    after = after.reshape(len(x), -1)
    low, high, steep = _surroundings(w, ground, x, y, reach)
    return (
        np.all(steep)
        and np.all(after.max(axis=1) <= high + 1e-6)
        and np.all(after.min(axis=1) >= low - 1e-6)
    )


def _steel(w):
    """Every corner of the bucket's meshes and lip, from the bucket's own origin."""
    m, body = w.model, w.model.body("bucket").id
    points = []
    for geom in np.flatnonzero((m.geom_bodyid == body) & (m.geom_type == mj.mjtGeom.mjGEOM_MESH)):
        mesh = m.mesh(m.geom_dataid[geom])
        start, count = mesh.vertadr[0], mesh.vertnum[0]
        turn = np.empty(9)
        mj.mju_quat2Mat(turn, m.geom_quat[geom])
        vertices = m.mesh_vert[start : start + count]
        points.append(vertices @ turn.reshape(3, 3).T + m.geom_pos[geom])
    lip = m.site("bucket_tip").pos + np.outer((-_HALF_LIP_M, _HALF_LIP_M), (0, 1, 0))
    return np.unique(np.vstack((*points, lip)), axis=0)


def _scraped(w, ground, steel, xy, reach):
    """Which columns the bucket can raise and which it can lower, and how low its steel went.

    Steel moves only soil that stands higher. It lowers soil where it passes and throws it no
    further than one push. Slides can spread either.
    """
    low, high = steel[..., :2].min(axis=(0, 1)), steel[..., :2].max(axis=(0, 1))
    depth = steel[..., 2].min() - _CHATTER_M
    dx, n = w._dx * len(w.height) / len(ground), len(ground)
    first = np.floor((low - _YIELD_M + 10) / dx).astype(int).clip(0, n - 1) - 1
    last = np.floor((high + _YIELD_M + 10) / dx).astype(int).clip(0, n - 1) + 2
    under = ground[max(0, first[0]) : last[0], max(0, first[1]) : last[1]]
    if depth >= under.max():
        return np.zeros((2, len(xy)), bool), np.inf
    margin = _YIELD_M + dx + (reach + 0.5) * w._dx
    beyond = np.maximum(low - xy, xy - high).max(axis=1)
    return (beyond <= margin + _PUSH_M, beyond <= margin), depth


def _carried(before, old, new):
    """Bound the contact cells of a column whose mean changed while nothing moved them apart."""
    old, new = old[:, None].astype(float), new[:, None].astype(float)
    shifted = before + (new - old)
    scale = np.divide(new + 2, old + 2, out=np.ones_like(new), where=old > -2)
    scaled = new + (before - old) * scale
    return np.minimum(shifted, scaled), np.maximum(shifted, scaled)


def _reshaped(w, ground, x, y, values, after, bucket, landed, reach):
    """Whether the bucket, a landing or a slide explains how contact cells moved in a column.

    Tracks press a column as a whole, and its compaction tells how far before a slide refills it.
    Soil that slides off loosens, which hides up to the column's strain of what slid, and no more
    slides in a frame than the relief around it. A slide needs a slope above repose and stays
    between the heights around it. The bucket can also dig as low as its steel, and a landing
    only adds soil.
    """
    old, new = values[0][:, 0], values[1][:, 0]
    sunk = np.maximum(0, values[1][:, 1] - values[0][:, 1])
    k = len(ground) // len(w.height)
    cells = x * len(w.height) + y
    columns = ground.reshape(len(w.height), k, len(w.height), k)
    before = columns[x, :, y].reshape(len(x), -1)
    low, high = _carried(before, old, new)
    (pushed, dug), depth = bucket
    moved = np.any((after < low - 1e-6) | (after > high + 1e-6), axis=1)
    moved &= ~dug | (after.min(axis=1) < depth)
    if not moved.any():
        return True
    low = np.minimum(low, _carried(before, old, old - sunk)[0])
    packed = np.maximum(values[0][:, 1], values[1][:, 1])
    strain = packed / np.maximum(2 + new + packed, 1e-6)
    left = np.flatnonzero(moved)
    for near in range(reach + 1):
        at = x[left], y[left]
        floor, top, steep = _surroundings(w, ground, *at, near)
        previous = _lay(w, ground, cells, low, save=True)
        pressed = _surroundings(w, ground, *at, near)
        _lay(w, ground, cells, previous)
        floor, top = np.minimum(floor, pressed[0]), np.maximum(top, pressed[1])
        floor -= strain[left] * (top - floor)
        floor = np.where(dug[left], np.minimum(floor, depth), floor)
        slid = (steep | pressed[2]) & (after[left].max(axis=1) <= top + 1e-6)
        explained = slid | pushed[left] | landed[left]
        left = left[~explained | (after[left].min(axis=1) < floor - 1e-6)]
        if not len(left):
            return True
    return False


def _balanced_slopes(x, y, reach, nearby, change):
    """Connect changed patches within a frame of slope transport. Isolated patches conserve mass."""
    return _balanced_patches(x, y, 2 * reach + 1, change, nearby)


def _components(labels, stride):
    blocks = dict(zip(labels.tolist(), range(len(labels)), strict=True))
    while blocks:
        _, first = blocks.popitem()
        group = [first]
        for i in group:
            for offset in (-stride, 0, stride):
                for step in (-1, 0, 1):
                    j = blocks.pop(int(labels[i]) + offset + step, None)
                    if j is not None:
                        group.append(j)
        yield group


def _balanced_patches(x, y, width, change, nearby=None, moved=0.0):
    stride = int(y.max() // width) + 3
    labels, index = np.unique((x // width) * stride + y // width, return_inverse=True)
    net = np.bincount(index, weights=change)
    sources = set() if nearby is None else set(index[nearby])
    errors = [
        abs(net[group].sum()) for group in _components(labels, stride) if sources.isdisjoint(group)
    ]
    return max(errors, default=0) <= 1e-5 or sum(errors) <= 2 * moved


def _local_balance(w, tip, ids, net, impacts, lip):
    """Bound each touching group's imbalance by the movement within one push of its bounds."""
    n = len(w.height)
    x, y = np.divmod(ids, n)
    changed = np.abs(net) > 1e-8 / max(1, len(net))
    if not changed.any():
        return True
    unit = w.soil.density * w._dx**2
    height = net / unit
    width = int(np.ceil(_PUSH_M / w._dx))
    if not _balanced_patches(x[changed], y[changed], width, height[changed]):
        return False
    active = np.flatnonzero(changed)
    isolated = np.zeros_like(changed)
    residual = 0.0
    if lip is not None:
        reach = _near(_centres(w, ids), tip[None, :2])
    for group in _components(x[active] * (n + 2) + y[active], n + 2):
        cells = active[group]
        error = abs(height[cells].sum())
        if error <= 1e-5:
            if impacts.isdisjoint(cells):
                isolated[cells] = True
                residual += error
            else:
                changed[cells] = False
            continue
        nearby = (x >= x[cells].min() - width) & (x <= x[cells].max() + width)
        nearby &= (y >= y[cells].min() - width) & (y <= y[cells].max() + width)
        if lip is not None:
            if lip in cells:
                nearby |= reach
            elif reach[cells].any():
                nearby[lip] = True
        nearby[cells] = False
        if error > 1e-5 + np.abs(height[nearby]).sum():
            return False
    if residual <= 1e-5:
        changed[isolated] = False
    return not changed.any() or _balanced_patches(
        x[changed], y[changed], width, height[changed], moved=_SETTLED_KG / unit
    )


def _balanced_transfers(w, tip, exchange, impacts, cut, land):
    """Balance each patch after local pickup and landing, including same-frame spills."""
    ids, net, gross = exchange
    _, end, landed = impacts
    direct = land - landed.sum()
    if gross is None:
        direct -= cut
    else:
        net = net + gross
    if abs(direct) > 1e-8:
        end = np.vstack((end, tip))
        landed = np.append(landed, direct)
    n = len(w.height)
    impact_cells = set()
    lip = None
    if len(end):
        ij = np.floor((end[:, :2] + 10) / w._dx).astype(int).clip(0, n - 1)
        columns = np.concatenate((ids, ij[:, 0] * n + ij[:, 1]))
        ids, index = np.unique(columns, return_inverse=True)
        net = np.bincount(index, weights=np.concatenate((net, -landed)))
        impact_cells.update(index[-len(end) :][landed > 0])
        if abs(direct) > 1e-8:
            lip = index[-1]
    return _local_balance(w, tip, ids, net, impact_cells, lip)


def _terrain_events(w, failures):
    """Bound each change by the swept machine, falling packets or a prior unstable slope."""
    dx = w._dx
    n = len(w.height)
    height = w.height.copy()
    compaction = w.compaction.copy()
    ground = _ground(w)[0].copy()
    heights = w._values[:, 0] if w._parts is None else w._parts
    d = mj.MjData(w.model)
    reach = {0.1: 1, 0.05: 2, 0.025: 8}[dx]
    radius = np.sqrt(2) * reach * dx
    bucket = None if w._parts is None else _steel(w)
    prev = None
    air = 0.0
    for frame, row in enumerate(w._frames):
        d.qpos[:] = row[: w.model.nq]
        mj.mj_fwdKinematics(w.model, d)
        centres = np.stack((d.qpos[:3], d.body("bucket").xpos, d.site("bucket_tip").xpos))
        body = d.body("bucket")
        steel = None if bucket is None else bucket @ body.xmat.reshape(3, 3).T + body.xpos
        if prev is None:
            prev, prior = centres, steel
            continue
        a, b = w._offsets[frame : frame + 2]
        cells = w._cells[a:b]
        x, y = np.divmod(cells, n)
        xy = np.column_stack((x, y)) * dx + (0.5 * dx - 10)
        values = w._values[a:b]
        change = values.sum(axis=1, dtype=float) - height[x, y] - compaction[x, y]
        exchange = _exchange(w, frame, cells, change * dx**2 * w.soil.density)
        impacts = _impacts(w, frame)
        before = len(failures)
        landing = _landing(w, frame, ground, cells, heights[a:b], impacts, exchange, failures)
        if len(failures) > before:
            return
        if len(cells):
            level = np.maximum(height[x, y], w._values[a:b, 0])
            nearby = np.zeros(len(x), bool)
            for k, extent in enumerate((2.3, 1.95)):
                travel = np.linalg.norm(centres[k] - prev[k])
                distance = np.linalg.norm(xy - prev[k, :2], axis=1)
                nearby |= (distance <= extent + radius + travel) & (
                    level + extent + travel >= prev[k, 2]
                )
            landed = np.zeros(len(x), bool)
            if landing is not None:
                margin = 0.30 + radius
                landed = np.all((xy >= landing[0] - margin) & (xy <= landing[1] + margin), axis=1)
                nearby |= landed
            for group in np.array_split(
                np.flatnonzero(~nearby), 1 + np.count_nonzero(~nearby) // 4096
            ):
                if not len(group):
                    break
                if not _slid(w, ground, x[group], y[group], heights[a:b][group], reach):
                    failures.append(f"Unexplained terrain change at frame {frame}")
                    return
            if not nearby.all() and not _balanced_slopes(x, y, reach, nearby, change):
                failures.append(f"Unbalanced slope transfer at frame {frame}")
                return
            if bucket is not None:
                scraped = _scraped(w, ground, np.stack((prior, steel)), xy, reach)
                levels = np.column_stack((height[x, y], compaction[x, y])), values
                soil = levels, heights[a:b], scraped, landed, reach
                if not _reshaped(w, ground, x, y, *soil):
                    failures.append(f"Unexplained change within a column at frame {frame}")
                    return
            height[x, y], compaction[x, y] = values.T
            _lay(w, ground, cells, heights[a:b])
        cut, _, spill, dump = row[-12:-8] - w._frames[frame - 1, -12:-8]
        start, end = w._packet_offsets[frame : frame + 2]
        prior_air, air = air, w._packets[start:end, 3].sum()
        land = prior_air + spill + dump - air
        if not _balanced_transfers(w, prev[2], exchange, impacts, cut, land):
            failures.append(f"Unbalanced local soil transfer at frame {frame}")
        prev, prior = centres, steel


def _flight(w, failures):
    g = np.array([0, 0, -9.81])
    dt = 1 / FPS
    tracked = 0
    peak = 0.0
    last, speed = np.empty(0, np.int32), np.empty((0, 3))
    older = previous = np.empty((0, 4))
    for frame, (start, end) in enumerate(
        zip(w._packet_offsets[:-1], w._packet_offsets[1:], strict=True)
    ):
        air = w._packets[start:end]
        if w._slots is None:
            if len(previous) and len(air) >= len(previous) >= len(older) > 0:
                n = len(older)
                if np.array_equal(older[:, 3], previous[:n, 3]) and np.array_equal(
                    older[:, 3], air[:n, 3]
                ):
                    error = air[:n, :3] - 2 * previous[:n, :3] + older[:, :3] - g * dt**2
                    if np.max(abs(error)) > 1e-5:
                        failures.append(f"Ballistic discontinuity at frame {frame - 1}")
                        break
                    tracked += n
            older, previous = previous, air
            continue
        slots = w._slots[start:end]
        if np.any(np.diff(slots) <= 0):
            raise ValueError(f"Unordered flight slots at frame {frame}")
        if frame and (len(air) or len(previous)):
            _, old, new = np.intersect1d(last, slots, assume_unique=True, return_indices=True)
            released = (w._frames[frame, -10:-8] - w._frames[frame - 1, -10:-8]).sum()
            if air[:, 3].sum() - air[new, 3].sum() > released + 1e-6:
                failures.append(f"Unfunded airborne mass at frame {frame}")
            if len(new):
                tracked += len(new)
                predicted = previous[old, :3] + dt * (speed[old] + 0.5 * dt * g)
                error = np.max(abs(air[new, :3] - predicted))
                peak = max(peak, error)
                if (
                    error > 1e-5
                    or np.max(abs(w._velocity[start:end][new] - speed[old] - dt * g)) > 1e-5
                    or not np.array_equal(air[new, 3], previous[old, 3])
                ):
                    failures.append(f"Ballistic discontinuity at frame {frame}")
                    break
        last, previous, speed = slots, air, w._velocity[start:end]
    return dict(
        packet_intervals=tracked, max_position_error_m=peak if w._slots is not None else None
    )


def _finite_number(value):
    return type(value) in (int, float) and abs(value) <= sys.float_info.max


def _matches_result(key, expected, recorded):
    if isinstance(expected, bool):
        if isinstance(recorded, bool):
            return recorded == expected
    elif _finite_number(recorded):
        if key in ("time_s", "steps"):
            return recorded == expected
        return np.isclose(expected, float(recorded), rtol=1e-7, atol=1e-6)
    raise ValueError(f"Invalid recorded result for {key}")


def _events(w, failures):
    from hma.world.sensors import Sensors, vector

    sensors = Sensors(w.job.rng(10), ideal=w.ideal)
    if w.signals.shape != (len(w.commands) + 1, 31):
        raise ValueError("Invalid instrument trace")
    events = []
    unsupported = 0
    peaks = np.zeros(2)
    cuts = enumerate(_standing_cuts(w))
    tip = w.data.site("bucket_tip").xpos
    for i in range(len(w.commands) + 1):
        if i:
            prev = tip.copy()
            cut, _, spill, dump = w._frames[i, -12:-8] - w.inventory
            if cut > 1e-8:
                source = _cut_source(w, prev)
            prior_air = w.airborne
            w.index = i
            w._restore(i - 1)
            mj.mj_fwdPosition(w.model, w.data)
            land = prior_air + spill + dump - w.airborne
            if cut > 1e-8:
                failures.extend(_cut_faults(source, cut, min(tip[2], prev[2]), cuts, i))
            for name in (*_RUNNERS, "bucket_shell", "bucket_cheek_1", "bucket_cheek_2"):
                nearest, depth, _ = _overlap(w, name)
                if name in _RUNNERS:
                    peaks[0] = max(peaks[0], nearest)
                peaks[1] = max(peaks[1], depth)
            if i > FPS:
                unsupported = unsupported + 1 if not np.any(w.loads) else 0
                if unsupported == 1 + int(np.ceil(0.1 * FPS)):
                    failures.append(f"Missing track support at frame {i}")
            if len(w.particles):
                if _buried(w):
                    failures.append(f"Airborne material underground at frame {i}")
                start, end = w._packet_offsets[i : i + 2]
                prior = w._slots[w._packet_offsets[i - 1] : start]
                born = ~np.isin(w._slots[start:end], prior, assume_unique=True)
                opening = w.data.body("bucket")
                mouth = opening.xpos + 0.55 * opening.xmat.reshape(3, 3)[:, 2]
                points = w.particles[born, :3]
                if len(points) and np.any(
                    np.minimum(
                        np.linalg.norm(points - tip, axis=1), np.linalg.norm(points - mouth, axis=1)
                    )
                    > 0.65 + np.linalg.norm(tip - prev)
                ):
                    failures.append(f"Release away from bucket at frame {i}")
            for name, mass in (("cut", cut), ("spill", spill), ("dump", dump), ("land", land)):
                if mass > 1e-7:
                    events.append((i, name, float(mass)))
        packet = sensors.observe(i, w.data.qpos, w.data.qvel, w.oil["pressure"])
        if not np.array_equal(w.signals[i], np.r_[packet["timestamp"], vector(packet)]):
            failures.append(f"Instrument mismatch at frame {i}")
            break
    dx = w._dx
    if w.index != len(w.commands):
        return dict(events=events, inspect_wall=True)
    result = scoring.score(
        w.job.bed(dx),
        w.job.target(dx),
        *w.job.masks(dx),
        w.height,
        w.compaction,
        w.inventory,
        w.airborne,
        dx=dx,
        density=w.soil.density,
    )
    recorded = np.array([w.summary["runner_nearest_m"], w.summary["steel_depth_m"]])
    if np.any((peaks > scoring.MAX_CONTACT_M) & (recorded <= scoring.MAX_CONTACT_M)):
        failures.append("Unreported contact in replay")
    inspect = bool(max(peaks.max(), recorded.max()) > scoring.MAX_CONTACT_M)
    result["complete"] = result["complete"] and not inspect
    result.update(
        inspect_contact=inspect,
        claimed=w.claim,
        false_finish=w.claim and not result["complete"],
        timeout=not w.claim and not result["complete"] and w.index == w.horizon,
        time_s=len(w.commands) / FPS,
        steps=w.index * w.hz // FPS,
    )
    for key, value in result.items():
        if not _matches_result(key, value, w.summary.get(key)):
            failures.append(f"Recorded result disagrees with {key}")
    if failures and result["complete"]:
        result.update(complete=False, false_finish=w.claim, timeout=False)
    return dict(events=events, result=result, inspect_wall=inspect, final=w.earthwork())


def _measurements(w, failures):
    """Substep maxima must at least cover the samples retained at decision times."""
    m = w.summary
    required = {
        "runner_nearest_m",
        "steel_depth_m",
        "positive_work_j",
        "peak_resistance_n",
        "max_pressure_pa",
        "max_power_w",
        "shaft_j",
        "longest_unsupported_s",
        "peak_tilt_rad",
        "steps",
    }
    if w.job is not None:
        required.add("max_step_residual_fraction")
    if (
        not isinstance(m, dict)
        or not _finite_number(m.get("residual_j"))
        or any(not _finite_number(m.get(k)) or m[k] < 0 for k in required)
    ):
        raise ValueError("Invalid recorded measurements")
    if w.job is not None:
        if type(m["steps"]) is not int:
            raise ValueError("Invalid recorded steps")
        for key in ("runner_tick", "steel_tick"):
            if type(m.get(key)) is not int or not 0 <= m[key] <= len(w.commands):
                raise ValueError(f"Invalid recorded {key}")
    if m["steps"] != len(w.commands) * w.hz // FPS:
        failures.append("Substep count disagrees with duration")
    if abs(m["residual_j"]) > 0.02 * m["shaft_j"] + 1e-6:
        failures.append("Hydraulic energy discrepancy exceeds 2%")
    f = w._frames
    tilt = 2 * np.arcsin(min(1.0, np.linalg.norm(f[:, 4:6], axis=1).max()))
    if m["longest_unsupported_s"] >= 0.1 or max(m["peak_tilt_rad"], tilt) > np.radians(20):
        failures.append("Operating limit exceeded")
    oil = w._oil[1:]
    empty = (f[:-1, -11] == 0) & (f[1:, -11] == 0) & (np.diff(f[:, -12]) == 0)
    lower = {
        "max_pressure_pa": oil["pressure"].max(initial=0),
        "max_power_w": oil["shaft"].max(initial=0),
        "shaft_j": oil["shaft"].sum() / w.hz,
        "positive_work_j": np.maximum(oil["work"], 0).sum(),
        "peak_tilt_rad": tilt,
        "peak_resistance_n": np.linalg.norm(f[1:, -3:][empty], axis=1).max(initial=0),
    }
    for key, observed in lower.items():
        if m[key] + 1e-6 * max(1.0, observed) < observed:
            failures.append(f"Recorded {key} below observed samples")


def _rounding(w, device, a, b, mean):
    """Bound how far a sound pose step can be from the average velocity of its physics steps.

    The solver adds velocity times the timestep to a position once per physics step, and only the
    sum is rounded. A turn also depends on the order of its parts, by at most a quarter of the
    square of the angle swept. Between readings it may be a little faster than any of them.
    """
    nq = w.model.nq
    eps = np.finfo(float if device == "cpu" else np.float32).eps
    size = np.maximum(np.abs(a[:nq]), np.abs(b[:nq])).clip(1)
    limit = np.empty(w.model.nv)
    limit[:3], limit[6:] = size[:3], size[7:]
    limit *= 0.5 * eps * w.hz / FPS
    rates = np.linalg.norm([a[nq + 3 : nq + 6], b[nq + 3 : nq + 6], mean[3:6]], axis=1)
    swept = (rates.max() + _SPIN_RAD_S) / FPS
    limit[3:6] = 4 * eps * w.hz / FPS + swept**2 / 4
    return limit


def _rolled(w, device):
    """Turn the rollers by the average velocity, rounding every physics step as recorded.

    A graphics card keeps positions in single precision. At a steady speed every step can round
    the same way, by more the further a roller has turned, and a slow enough step moves nothing.
    """
    precision = float if device == "cpu" else np.float32
    start = w._frames[:-1, 11 : w.model.nq].astype(precision)
    step = (w._mean_velocity[1:, 10:] / w.hz).astype(precision)
    end = start.copy()
    for _ in range(w.hz // FPS):
        end += step
    return end.astype(float) - start


def _motion(w, device, failures):
    """Compare every pose step with the velocities, at the frame ends if there is no average."""
    nq, nv = w.model.nq, w.model.nv
    displacement = np.empty(nv)
    drift = np.zeros(nv)
    rolled = _rolled(w, device) if w._mean_velocity is not None else None
    for frame, (a, b) in enumerate(zip(w._frames[:-1], w._frames[1:], strict=True), 1):
        mj.mj_differentiatePos(w.model, displacement, 1.0, a[:nq], b[:nq])
        error = displacement - (a[nq : nq + nv] + b[nq : nq + nv]) / (2 * FPS)
        wrong = np.max(np.abs(error)) > 0.01
        if w._mean_velocity is not None:
            mean = w._mean_velocity[frame]
            error = displacement - mean / FPS
            wrong |= np.any(np.abs(error) > _rounding(w, device, a, b, mean))
            exact, rounded = error[10:], displacement[10:] - rolled[frame - 1]
            nearest = np.where(np.abs(exact) < np.abs(rounded), exact, rounded)
            error[10:] = np.where(exact * rounded > 0, nearest, 0)
        drift += error
        if wrong or np.max(np.abs(drift)) > 0.05:
            failures.append(f"Pose disagrees with velocity at frame {frame}")
            break


def verify(path, *, lane=0):
    """Use recorded states and mesh geometry. Contact kernels are never called during replay."""
    w = Dig(replay=path, lane=lane)
    if w.job is None and not np.array_equal(w.commands, schedule()[0]):
        raise ValueError("Verification requires the current two-pass schedule")
    failures = []
    with Path(path).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    with np.load(path, allow_pickle=False) as archive:
        device, versions, revision, source = read_provenance(archive, required=w._slots is not None)
        includes_weight = archive.get("resistance_includes_weight", np.array(True))
        if includes_weight.shape != () or includes_weight.dtype != bool:
            raise ValueError("Invalid recorded resistance definition")
    _motion(w, device, failures)
    if w._slots is not None:
        _measurements(w, failures)
        _terrain_events(w, failures)
    flight = _flight(w, failures)
    case = _events(w, failures) if w.job is not None else _reference(w, failures)
    if w.job is not None:
        case["original_attempt"] = w.original_attempt
        case["monitor_source"] = "recording"
        case["scoring"] = scoring.comparison(w.recorded_rule, scoring.rule())
        if "result" in case:
            case["result_source"] = "rescore"
    monitor = w.summary.copy()
    if "peak_resistance_n" in monitor:
        case["resistance_includes_weight"] = includes_weight.item()
    if failures and "complete" in monitor:
        monitor["recorded_complete"] = monitor.pop("complete")
    return {
        "sha256": digest,
        "device": device,
        "versions": versions,
        "material": w.material,
        "job": w.job.parameters() if w.job is not None else None,
        "model_sha256": w._signature,
        "cell_m": w._dx,
        "hz": w.hz,
        "revision": revision,
        "source_sha256": source,
        "flight": flight,
        "monitor": monitor,
        "failures": failures,
        **case,
    }


def _reference(w, failures):
    nq = w.model.nq
    w.step(FPS)
    weight = -w.model.body_mass.sum() * w.model.opt.gravity[2]
    support = w.loads.sum() / weight
    if abs(support - 1) > 0.01:
        failures.append("Settled loads differ from machine weight by more than 1%")
    if np.any(w._frames[FPS:, -8:-6] <= 0):
        failures.append("Missing track support after settling")
    for frame in np.flatnonzero(np.diff(w._frames[:, -12]) > 1e-8):
        if not w._stages[frame].startswith(("Enter ", "Cut ", "Curl ", "Lift ")):
            failures.append(f"Unexpected cutting during {w._stages[frame]} at frame {frame + 1}")
    passes = [_pass(w, i, failures) for i in (1, 2)]
    w.step(w._stages.index("Drive") - w.index)
    parked = w.data.qpos[:2].copy()
    if np.max(np.linalg.norm(w._frames[: w.index + 1, :2], axis=1)) > 0.05:
        failures.append("Parked machine moved more than 50 mm")
    before = w.earthwork()
    drive = w._frames[w.index :]
    belt = (drive[:, 11:nq] - drive[0, 11:nq]).reshape(len(drive), 2, -1).mean(axis=2) * RADIUS
    if np.max(np.abs(belt - (drive[:, :1] - drive[0, 0]))) > 0.3:
        failures.append("Belt travel disagrees with base motion")
    velocity = drive[:, w.model.nq : w.model.nq + 3]
    distance = np.cumsum((velocity[1:] + velocity[:-1]) / (2 * FPS), axis=0)
    if np.max(np.abs(drive[1:, :3] - drive[0, :3] - distance)) > 0.05:
        failures.append("Drive displacement disagrees with recorded velocity")
    brake = w._stages.index("Brake")
    if w._frames[brake, 0] - parked[0] < 7:
        failures.append("Insufficient progress before braking")
    w.step(len(w.commands) - w.index)
    final = w.earthwork()
    if w.data.qpos[0] - parked[0] <= 7.5 or np.linalg.norm(w.data.qvel[:3]) > 0.01:
        failures.append("Incomplete drive or failure to stop")
    return {
        "settled_weight_fraction": support,
        "passes": passes,
        "parked_displacement_m": np.linalg.norm(parked),
        "travel_m": w.data.qpos[0] - parked[0],
        "before_drive": before,
        "final": final,
        "inspect_wall": max(w.summary.get("runner_nearest_m", 0), w.summary.get("steel_depth_m", 0))
        > 0.05
        or any(peak["depth_m"] > 0.05 for p in passes for peak in p["steel"].values()),
        "failures": failures,
    }


def _compare(result, other):
    if (
        other["failures"]
        or other.get("inspect_wall")
        or other["material"] != result["material"]
        or "passes" not in other
    ):
        raise ValueError("Expected a passing reference on the same soil")
    result["reference_sha256"] = other["sha256"]
    values = [p["carry_kg"] for p in result["passes"]] + [result["final"]["cut_kg"]]
    baseline = [p["carry_kg"] for p in other["passes"]] + [other["final"]["cut_kg"]]
    change = np.array(values) / baseline - 1
    result["relative_change"] = dict(zip(("carry_1", "carry_2", "cut"), change, strict=True))
    for key, limit in (("positive_work_j", 0.1), ("peak_resistance_n", 0.2)):
        if key in other.get("monitor", {}):
            base = other["monitor"][key]
            if key not in result["monitor"] or base <= 0:
                raise ValueError(f"Missing comparison for {key}")
            if key == "peak_resistance_n" and (
                result.get("resistance_includes_weight", True)
                != other.get("resistance_includes_weight", True)
            ):
                raise ValueError("Cannot compare peak resistance with and without carried weight")
            delta = result["monitor"][key] / base - 1
            result["relative_change"][key] = delta
            if abs(delta) > limit:
                result["failures"].append(f"{key} changed by more than {limit:.0%}")
    if np.any(abs(change) > 0.1):
        result["failures"].append("Carry or total cut changed by more than 10%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--lane", type=int, default=0)
    parser.add_argument("--reference", type=Path, help="compare with a finer or accepted run")
    args = parser.parse_args()
    try:
        result = verify(args.recording, lane=args.lane)
        if args.reference:
            if "passes" not in result:
                raise ValueError("Compare only like two-pass benchmarks")
            _compare(result, verify(args.reference))
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, KeyError, OSError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    if result["failures"]:
        parser.exit(1)
    if result.get("inspect_wall"):
        parser.exit(2, "Unresolved contact needs inspection\n")


if __name__ == "__main__":
    main()
