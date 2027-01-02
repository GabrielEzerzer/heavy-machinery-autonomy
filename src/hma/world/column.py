"""The heights kept within a column of soil, on a four by four grid of contact cells.
A column no wider than a contact cell is moved as a whole.
"""

import warp as wp

SIDE = 4
SAMPLES = SIDE**2
CELL = 0.025


def parts(dx):
    """Contact cells along a side of a column."""
    return SIDE if dx > 1.001 * CELL else 1


@wp.func
def surface(local: float, mean: float, top: float):
    """A height kept when its column stood at the mean, now that the column stands at the top."""
    if top < mean:
        return top + (local - mean) * ((top + 2.0) / (mean + 2.0))
    return local + (top - mean)
