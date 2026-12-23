"""Onboard evidence for one relative cut. No training credit without a new view and a quiet load."""

from dataclasses import dataclass

import numpy as np

from hma.machine.cylinders import areas, cylinder_length
from hma.machine.kinematics import ARM_LENGTH, BOOM_LENGTH, BUCKET_LENGTH
from hma.world.dig import FPS
from hma.world.memory import CELL, HALF, change

WINDOW = FPS // 2


@dataclass(frozen=True)
class Load:
    estimate_kg: float
    uncertainty_kg: float

    @property
    def retained(self):
        return self.estimate_kg > self.uncertainty_kg


def weigh(samples, empty, now_s):
    """Compare half a second against a known empty sweep at matching pose and rates.

    Reject fast attachment motion, unsupported poses and missing or repeated samples.
    The pressure allowance spans three standard deviations on two independent bias pairs.
    The load centre is approximated halfway down the pin-to-tip line.
    """
    if len(samples) != WINDOW or len(empty) != WINDOW:
        return None
    for rows in (samples, empty):
        times = np.array([p["timestamp"][0] for p in rows])
        if not np.all(np.diff(times) == 1 / FPS):
            return None
        if rows is samples and not 0 <= now_s - times[-1] <= 1 / FPS:
            return None

    def readings(rows):
        return (
            np.array([p["joint"] for p in rows]),
            np.array([p["velocity"][:4] for p in rows]),
            np.array([p["pressure"][1] for p in rows]),
        )

    q, v, p = readings(samples)
    ref, rates, baseline = readings(empty)
    if not all(np.isfinite(a).all() for a in (q, v, p, ref, rates, baseline)):
        return None
    if (
        np.max(abs(q - ref)) > 0.01
        or np.max(abs(v - rates)) > 0.04
        or max(np.max(abs(v[:, 1:])), np.max(abs(rates[:, 1:]))) > 0.05
    ):
        return None
    boom, arm, bucket = np.cumsum(q[:, 1:], axis=1).T
    reach = (
        BOOM_LENGTH * np.cos(boom) + ARM_LENGTH * np.cos(arm) + BUCKET_LENGTH / 2 * np.cos(bucket)
    )
    if reach.min() < 1:
        return None
    leverage = -cylinder_length("boom", boom)[1] / (9.81 * reach)
    ports = np.array(areas("boom")) * [1, -1]
    mass = ((p - baseline) @ ports) * leverage
    bias = 3 * np.sqrt(2) * 50_000 * np.linalg.norm(ports) * abs(leverage).max()
    return Load(float(mass.mean()), float(bias + 2 * mass.std()))


@dataclass(frozen=True)
class Patch:
    swing_rad: float
    near_m: float
    far_m: float
    side_m: float
    width_m: float
    depth_m: float
    overdig_m: float
    outside_m: float

    def __post_init__(self):
        if (
            not np.isfinite(list(vars(self).values())).all()
            or abs(self.swing_rad) > np.pi
            or not 0 < self.near_m < self.far_m < HALF
            or self.far_m - self.near_m < CELL * 2
            or self.width_m < CELL * 2
            or self.depth_m <= 0
            or min(self.outside_m, self.overdig_m) < 0
            or np.hypot(self.far_m, abs(self.side_m) + self.width_m / 2) > HALF - 1
        ):
            raise ValueError("Invalid patch")

    def coordinates(self):
        axis = (np.arange(round(2 * HALF / CELL)) + 0.5) * CELL - HALF
        c, s = np.cos(self.swing_rad), np.sin(self.swing_rad)
        return (
            c * axis[:, None] + s * axis[None, :],
            -s * axis[:, None] + c * axis[None, :] - self.side_m,
        )

    def depth(self):
        reach, side = self.coordinates()
        end = np.maximum(0, np.maximum(self.near_m - reach, reach - self.far_m))
        bank = np.maximum(0, abs(side) - self.width_m / 2)
        return self.depth_m - 0.4 * np.hypot(end, bank)

    def regions(self):
        gap = -self.depth() / 0.4
        return gap <= 0, (gap > 0) & (gap <= 0.5), (gap > 0.5) & (gap <= 1)


def measure(patch, before, view, disturbed_s, now_s):
    """Recompute net change from the original surface, never a sum over passes.

    A fresh ring beyond the work margin tests vertical alignment. Withheld cells
    remain in the denominator. Credit neither piles nor matching nearby losses.
    """
    area, border, ring = patch.regions()
    delta, sigma = change(before, view)
    seen = view["seen_s"]
    fresh = (
        (seen > disturbed_s)
        & (seen <= now_s)
        & (now_s - seen <= 1)
        & (before["seen_s"] <= disturbed_s)
        & np.isfinite(delta)
        & np.isfinite(sigma)
    )
    check = delta[fresh & ring]
    offset = float(np.median(check)) if len(check) else None
    aligned = (
        len(check) >= 200 and abs(offset) < 0.03 and np.percentile(abs(check - offset), 90) < 0.04
    )
    loss = np.where(fresh, -delta + (offset or 0), 0)
    error = np.where(fresh, 2 * sigma, 0)
    depth = patch.depth()[area]
    requested = depth.sum() * CELL**2
    net = np.minimum(loss[area], depth)
    removed = net.sum() * CELL**2
    fill = np.maximum(-loss[border], 0).sum() * CELL**2
    residual = requested - removed + fill
    uncertainty = np.minimum(np.maximum(0, net), error[area]).sum() * CELL**2
    over = np.maximum(loss[area] - depth, 0)
    outside = abs(loss[border])
    violated = (over > patch.overdig_m + error[area]).any() or (
        outside > patch.outside_m + error[border]
    ).any()
    coverage = float(fresh[area].mean())
    margin = float(fresh[border].mean())
    if not aligned or coverage < 0.9 or margin < 0.9:
        status = "insufficient_view"
    elif violated:
        status = "limit"
    elif requested - residual <= uncertainty + 1e-9:
        status = "unresolved"
    else:
        status = "measurable"
    return dict(
        status=status,
        current_share=coverage,
        border_share=margin,
        offset_m=offset,
        requested_m3=float(requested),
        residual_m3=float(residual),
        uncertainty_m3=float(uncertainty),
        overdig_m=float(over.max()),
        outside_m=float(outside.max()),
        relative_progress=float((requested - residual) / requested),
    )
