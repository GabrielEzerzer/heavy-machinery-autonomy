"""Find, at every physics step, the sites whose bucket cannot touch or move soil.

A site is idle only if its bucket is empty, nothing it cut is in the air, no earlier contact or cut
is unfinished, and its lowest steel hangs above every column of soil within reach. Any doubt, such
as a value that is not finite, makes it busy. Loaded or falling soil and soil that rises under the
bucket are seen at the step they happen, after the tracks have moved theirs.
"""

import numpy as np
import warp as wp

from hma.world import flight
from hma.world.cutting import _TIP, _WIDTH, _Advance
from hma.world.shell import _start

wp.set_module_options({"enable_backward": False})

CLEARANCE = 0.01
_GROUP = 8
_Columns = wp.types.vector(length=_GROUP, dtype=float)
_Corners = wp.types.matrix(shape=(_GROUP, 3), dtype=float)
_LIP = np.array([[0.0, 0.0, 0.0], [-0.134, 0.0, -0.124]]) + np.array(_TIP)


def outline(points):
    """Corners of a prism around the bucket and its lip that no point lies outside."""
    lip = np.vstack([_LIP + [0, side * 0.5 * _WIDTH, 0] for side in (-1, 1)])
    points = np.vstack((points, lip))
    side = points[:, [0, 2]]
    angles = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    turned = np.column_stack((np.cos(angles), np.sin(angles)))
    reach = (side @ turned.T).max(axis=0)
    after = np.roll(turned, -1, axis=0), np.roll(reach, -1)
    corners = np.linalg.solve(
        np.stack((turned, after[0]), axis=1), np.c_[reach, after[1]][..., None]
    )
    corners = corners[..., 0]
    return np.vstack(
        [np.insert(corners, 1, y, axis=1) for y in (points[:, 1].min(), points[:, 1].max())]
    )


@wp.kernel
def _highest(
    height: wp.array3d(dtype=float),
    compaction: wp.array3d(dtype=float),
    pose: wp.array2d(dtype=wp.transform),
    corners: wp.array(dtype=wp.vec3),
    dx: float,
    side: int,
    ground: wp.array(dtype=float),
    lowest: wp.array(dtype=float),
):
    """Share the columns and the corners of a site between lanes that read eight of them at once."""
    w, u = wp.tid()
    n = height.shape[1]
    bucket = pose[w, 1]
    count = corners.shape[0]
    low = wp.float32(wp.inf)
    for first in range(u, count, _GROUP * side):
        group = _Corners()
        for j in range(_GROUP):
            group[j] = corners[wp.min(first + j * side, count - 1)]
        for j in range(_GROUP):
            low = wp.min(low, wp.transform_point(bucket, group[j])[2])
    if low < wp.inf:
        wp.atomic_min(lowest, w, low)
    start = _start(bucket, dx, n, side)
    i = start[0] + u
    if i < 0 or i >= n:
        return
    top = wp.float32(-2.0)
    last = wp.min(n, start[1] + side)
    for first in range(wp.max(0, start[1]), last, _GROUP):
        heights, packed = _Columns(), _Columns()
        for k in range(_GROUP):
            j = wp.min(first + k, last - 1)
            heights[k] = height[w, i, j]
            packed[k] = compaction[w, i, j]
        for k in range(_GROUP):
            h, c = heights[k], packed[k]
            sound = wp.isfinite(h) and wp.isfinite(c) and c >= 0.0
            top = wp.max(top, wp.where(sound, h, wp.inf))
    if top > ground[w]:
        wp.atomic_max(ground, w, top)


@wp.kernel
def _judge(
    clearance: float,
    pose: wp.array2d(dtype=wp.transform),
    velocity: wp.array2d(dtype=wp.spatial_vector),
    corner: wp.array(dtype=float),
    ground: wp.array(dtype=float),
    uneven: wp.array(dtype=float),
    placed: wp.array(dtype=wp.transform),
    advance: wp.array(dtype=_Advance),
    inventory: wp.array2d(dtype=wp.float64),
    state: flight.Flight,
    stored: wp.array(dtype=int),
    ceiling: wp.array(dtype=int),
    dx: float,
    busy: wp.array(dtype=int),
    any_busy: wp.array(dtype=int),
    resistance: wp.array(dtype=float),
):
    w = wp.tid()
    bucket, before, prior = pose[w, 1], placed[w], advance[w]
    empty = inventory[w, 1] == wp.float64(0.0) and state.airborne[w] == wp.float64(0.0)
    for i in range(4):
        empty = empty and wp.isfinite(inventory[w, i]) and inventory[w, i] >= wp.float64(0.0)
    settled = prior.work == 0.0 and wp.length_sq(prior.direction) == 0.0
    settled = settled and stored[w] == 0 and ceiling[w] == 0
    settled = settled and state.live[w] == 0 and state.error[w] == 0
    lowest = corner[w]
    near = wp.bool(True)
    if wp.length_sq(wp.transform_get_rotation(before)) > 0.0:
        span = wp.transform_vector(bucket, wp.vec3(0.0, 1.0, 0.0))
        old_span = wp.transform_vector(before, wp.vec3(0.0, 1.0, 0.0))
        edge, old_edge = wp.transform_point(bucket, _TIP), wp.transform_point(before, _TIP)
        tilt = wp.max(wp.abs(old_span[2]), wp.abs(span[2]))
        lowest = wp.min(lowest, old_edge[2] - 0.5 * _WIDTH * tilt)
        moved = wp.length(edge - old_edge) + 0.5 * _WIDTH * wp.length(span - old_span)
        near = moved < dx
    place, turn = wp.transform_get_translation(bucket), wp.transform_get_rotation(bucket)
    known = wp.isfinite(place) and wp.isfinite(turn) and wp.isfinite(velocity[w, 1])
    clear = lowest - clearance > ground[w] + wp.max(0.0, uneven[w])
    if known and empty and settled and near and clear:
        busy[w] = 0
        resistance[w] = 0.0
    else:
        busy[w] = 1
        any_busy[0] = 1


class Idle:
    def __init__(self, terrain):
        t, tool, bed, device = terrain, terrain.tool, terrain.shell.bed, terrain.device
        self.busy = wp.ones(t.count, dtype=int, device=device)
        self.any = wp.ones(1, dtype=int, device=device)
        self.ground = wp.empty(t.count, dtype=float, device=device)
        self.lowest = wp.empty(t.count, dtype=float, device=device)
        self.clearance = CLEARANCE
        corners = wp.array(outline(t.shell.steel.points.numpy()), dtype=wp.vec3, device=device)
        side = bed.flow.shape[1]
        self._shape = t.count, side
        self._soil = [t.height, t.compaction, t.pose, corners, t.dx, side, self.ground]
        self._soil += [self.lowest]
        self._machine = [t.pose, t.velocity, self.lowest, self.ground, tool.uneven, tool._previous]
        self._machine += [tool._advance, tool.inventory, tool._flight, bed.has_stored]
        self._machine += [t.slopes._dirty_ceiling, t.dx, self.busy, self.any, t.resistance]

    def look(self):
        """Mark the busy sites for this step from the soil and poses it starts with."""
        device = self.busy.device
        self.ground.fill_(-2.0)
        self.lowest.fill_(wp.inf)
        self.any.zero_()
        wp.launch(_highest, self._shape, self._soil, device=device)
        wp.launch(_judge, len(self.busy), [self.clearance, *self._machine], device=device)
