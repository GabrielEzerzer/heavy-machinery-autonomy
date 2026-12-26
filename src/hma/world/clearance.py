"""Conservative substep clearance for the rigid implement against the inspection guards.
Project each geom's local bounding box onto the guard axes, allowing a millimetre of margin.
"""

from functools import cache

import numpy as np

from hma.world.faults import MachineFault

CLEARANCE_BIT = 1 << 29
_MARGIN = 0.001


class Clearance:
    def __init__(self, model):
        body = model.geom_bodyid
        hidden = model.geom_group == 3
        guards = np.flatnonzero(hidden & (body == model.body("base").id))
        house = model.geom("house_guard").id
        boom = np.flatnonzero(hidden & (body == model.body("boom").id))
        tool = np.flatnonzero((body == model.body("arm").id) | (body == model.body("bucket").id))
        pairs = [(i, j) for i in np.r_[boom, tool] for j in guards]
        pairs.extend((i, house) for i in tool)
        self.moving, self.fixed = np.array(pairs, dtype=np.int32).T
        self.offset = model.geom_aabb[self.moving, :3]
        self.extent = model.geom_aabb[self.moving, 3:]
        self.limit = model.geom_size[self.fixed] + _MARGIN

    def check(self, data):
        """Check the current forwarded pose, including when rigid contacts are disabled."""
        i, j = self.moving, self.fixed
        rotation = data.geom_xmat.reshape(-1, 3, 3)
        axes = rotation[j].transpose(0, 2, 1)
        relative = axes @ rotation[i]
        delta = data.geom_xpos[i] - data.geom_xpos[j]
        centre = axes @ delta[..., None] + relative @ self.offset[..., None]
        radius = np.abs(relative) @ self.extent[..., None]
        separated = np.abs(centre[..., 0]) > self.limit + radius[..., 0]
        if not separated.any(axis=1).all():
            raise MachineFault("Insufficient machine clearance. Discard run.")

    def cuda(self):
        import warp as wp

        kernel = _kernel()
        pairs = wp.array(np.stack((self.moving, self.fixed), axis=1), dtype=wp.vec2i)
        boxes = [wp.array(a, dtype=wp.vec3) for a in (self.offset, self.extent, self.limit)]

        def check(data):
            args = [pairs, *boxes, data.geom_xpos, data.geom_xmat, data.overflow]
            wp.launch(kernel, (data.nworld, len(pairs)), args)

        return check


@cache
def _kernel():
    import warp as wp

    @wp.kernel(enable_backward=False)
    def check(
        pairs: wp.array[wp.vec2i],
        offset: wp.array[wp.vec3],
        extent: wp.array[wp.vec3],
        limit: wp.array[wp.vec3],
        pos: wp.array2d[wp.vec3],
        rotation: wp.array2d[wp.mat33],
        overflow: wp.array[int],
    ):
        w, k = wp.tid()
        i, j = pairs[k][0], pairs[k][1]
        axes = wp.transpose(rotation[w, j])
        relative = axes * rotation[w, i]
        centre = axes * (pos[w, i] - pos[w, j]) + relative * offset[k]
        for axis in range(3):
            radius = wp.dot(wp.abs(relative[axis]), extent[k])
            if wp.abs(centre[axis]) > limit[k][axis] + radius:
                return
        wp.atomic_or(overflow, w, CLEARANCE_BIT)

    return check
