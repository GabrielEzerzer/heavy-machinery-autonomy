"""Parallel main pumps with ZX120 limits from docs/hydraulics.md.
The common rail, pressure margin, auxiliary load and efficiency are assumptions.
"""

from dataclasses import dataclass
from math import isfinite

import numpy as np

MAX_FLOW = 2 * 105 / 60_000
RELIEF = 34.3e6
MARGIN = 0.6e6
EFFICIENCY = 0.85
AUXILIARY = 3_000.0


@dataclass(frozen=True)
class Supply:
    pressure: float
    flow: np.ndarray
    shaft: float
    loss: float
    limited: bool


def _share(flow: np.ndarray, capacity: float, used: float = 0.0) -> tuple[float, bool]:
    """Scale a group in place and return cumulative flow and whether this group was cut."""
    peak = float(flow.max(initial=0))
    if peak > capacity:
        flow /= peak
    total = float(flow.sum())
    if peak <= capacity and used + total <= capacity:
        return used + total, False
    flow *= (capacity - used) / total
    return capacity, True


def allocate(
    pressure: np.ndarray,
    request: np.ndarray,
    *,
    power: float = 65_000.0,
    priority: np.ndarray | None = None,
) -> Supply:
    """Share one rail across inlet requests (m³/s) at branch gauge pressures (Pa).

    Every positive request signals its load before priority is applied. Shaft
    power and losses (W) include the auxiliaries even with both pumps idle.
    """
    pressure = np.asarray(pressure, dtype=float)
    flow = np.array(request, dtype=float, copy=True)
    power = float(power)
    if pressure.shape != flow.shape or flow.ndim not in (1, 2):
        raise ValueError("Expected matching vectors or matrices")
    if not ((pressure >= 0) & (pressure <= RELIEF)).all():
        raise ValueError("Branch pressures must lie between zero and main relief")
    if not (np.isfinite(flow) & (flow >= 0)).all():
        raise ValueError("Expected finite nonnegative inlet flows")
    if not isfinite(power) or power <= AUXILIARY:
        raise ValueError("Expected finite shaft power above the auxiliary load")
    if priority is not None:
        priority = np.asarray(priority)
        if priority.dtype != bool or priority.shape != flow.shape:
            raise ValueError("Expected a boolean priority mask matching the requests")

    active = pressure[flow > 0]
    if not active.size:
        return Supply(0.0, flow, AUXILIARY, AUXILIARY, False)

    rail = min(RELIEF, float(active.max()) + MARGIN)
    capacity = min(MAX_FLOW, (power - AUXILIARY) * EFFICIENCY / rail)
    if priority is None:
        total, limited = _share(flow, capacity)
    else:
        first, rest = flow[priority], flow[~priority]
        used, limited = _share(first, capacity)
        total, curtailed = _share(rest, capacity, used)
        flow[priority], flow[~priority] = first, rest
        limited = limited or curtailed

    shaft = AUXILIARY + rail * total / EFFICIENCY
    delivered = float(pressure.ravel() @ flow.ravel())
    return Supply(rail, flow, shaft, shaft - delivered, limited)
