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


def _distribute(request, priority, power, rail):
    capacity = min(MAX_FLOW, (power - AUXILIARY) * EFFICIENCY / rail)
    flow = request.copy()
    if priority is None:
        total, limited = _share(flow, capacity)
    else:
        first, rest = flow[priority], flow[~priority]
        used, limited = _share(first, capacity)
        total, curtailed = _share(rest, capacity, used)
        flow[priority], flow[~priority] = first, rest
        limited = limited or curtailed
    return flow, total, limited


def allocate(
    pressure: np.ndarray,
    request: np.ndarray,
    *,
    power: float = 65_000.0,
    priority: np.ndarray | None = None,
    pressure_at_flow=None,
) -> Supply:
    """Share one rail across inlet requests (m³/s) at branch gauge pressures (Pa).

    Every positive request signals its load before priority is applied. Shaft
    power and losses (W) include the auxiliaries even with both pumps idle.
    For moving chambers, pressure_at_flow gives a nondecreasing load per inlet.
    Higher rails can only decrease available flow. Bisect to the feasible side.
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

    active = flow > 0
    if not active.any():
        return Supply(0.0, flow, AUXILIARY, AUXILIARY, False)

    def required(load):
        return min(RELIEF, float(load[active].max()) + MARGIN)

    rail = required(pressure)
    request = flow
    flow, total, limited = _distribute(request, priority, power, rail)
    if limited and pressure_at_flow is not None:
        pressure = pressure_at_flow(flow)
        low = required(pressure)
        while rail - low > 100:
            trial = (rail + low) / 2
            candidate, amount, cut = _distribute(request, priority, power, trial)
            load = pressure_at_flow(candidate)
            if required(load) > trial:
                low = trial
            else:
                rail, pressure = trial, load
                flow, total, limited = candidate, amount, cut

    shaft = AUXILIARY + rail * total / EFFICIENCY
    delivered = float(pressure.ravel() @ flow.ravel())
    return Supply(rail, flow, shaft, shaft - delivered, limited)
