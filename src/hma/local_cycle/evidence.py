"""Onboard observations supporting one local transfer, separate from physical verification."""

from dataclasses import dataclass

import numpy as np

from hma.extraction.feedback import Load
from hma.world.dig import FPS
from hma.world.memory import CELL, HALF, POUR, change

APPROACH = 0.02
RETAINED = 0.03
LOSS = 0.25
LIMIT = 1.0
COVERAGE = 0.90
CLEAR_M = 0.4


@dataclass(frozen=True)
class Receiver:
    x: float
    y: float
    radius: float

    def distance(self, xy):
        return np.hypot(xy[0] - self.x, xy[1] - self.y)

    def regions(self):
        axis = (np.arange(round(2 * HALF / CELL)) + 0.5) * CELL - HALF
        d = self.distance((axis[:, None], axis[None, :])) - self.radius
        return d <= 0, (d > 0) & (d <= 0.5), (d > 0.5) & (d <= 1)


def deposit(zone, before, view, pre_s, release_s, now_s, allowance, lip):
    area, border, ring = zone.regions()
    delta, sigma = change(before, view)
    prior = pre_s - before["seen_s"]
    seen = view["seen_s"]
    valid = (
        (prior >= 0)
        & (prior <= 1)
        & (seen > release_s)
        & (seen <= now_s)
        & (now_s - seen <= 1)
        & np.isfinite(delta)
        & np.isfinite(sigma)
    )
    check = delta[ring & valid]
    offset = float(np.median(check)) if len(check) else None
    aligned = (
        len(check) >= 200
        and abs(offset) < 0.03
        and np.percentile(abs(check - offset), 90) < 0.04
    )
    inside = float(valid[area].mean())
    margin = float(valid[border].mean())
    gain = np.where(valid, delta - (offset or 0), 0)
    error = np.where(valid, 2 * sigma, 0)
    net = float(gain[area].sum() * CELL**2)
    uncertainty = float(np.minimum(np.maximum(0, gain[area]), error[area]).sum() * CELL**2)
    axis = (np.arange(len(area)) + 0.5) * CELL - HALF
    nearby = np.hypot(axis[:, None] - lip[0], axis[None, :] - lip[1]) <= 0.85
    unrelated = area & ~nearby
    unmatched = float(np.maximum(0, gain[unrelated] - error[unrelated]).sum() * CELL**2)
    damage = np.any(abs(gain[border]) > allowance + error[border])
    if not aligned or not pre_s < release_s < now_s or min(inside, margin) < COVERAGE:
        status = "insufficient_view"
    elif damage:
        status = "limit"
    elif net <= uncertainty + unmatched + 1e-9:
        status = "unresolved"
    else:
        status = "measurable"
    return dict(
        status=status, current_share=inside, border_share=margin, offset_m=offset,
        gain_m3=net, uncertainty_m3=uncertainty, unmatched_m3=unmatched,
    )


@dataclass(frozen=True)
class Sample:
    tick: int
    lip: tuple[float, float, float]
    low: float
    pitch: float
    contact: bool
    source: Load | None = None
    destination: Load | None = None


def lower(load):
    return load.estimate_kg - load.uncertainty_kg


def upper(load):
    return load.estimate_kg + load.uncertainty_kg


def supported(result, key):
    if not result or result["status"] != "measurable":
        return 0.0
    return max(0.0, result[key] - result["uncertainty_m3"] - result["unmatched_m3"])


class Transfer:
    """One load per assignment. Re-contact can start a new lift against the original grade."""

    def __init__(self, zone):
        self.zone = zone
        self.last = self.contact = self.lift = self.arrival = self.release = self.after = None
        self.excavation = self.gain = None
        self.fault = None
        self.loss = False
        self.events = []

    def fail(self, reason):
        if not self.fault or (reason == "limit" and self.fault != "limit"):
            self.fault = reason
            self.events.append((self.last, reason))

    def observe(self, sample):
        tick = sample.tick
        if self.last is not None and tick != self.last + 1:
            self.fail("missing_motion")
        self.last = tick
        if self.fault:
            if self.fault == "off_zone_release" and self.lift and not self.loss:
                load = sample.source or sample.destination
                if load and upper(load) < lower(self.lift.source):
                    self.loss = True
                    self.events.append((tick, "load_loss"))
            return
        inside = self.zone.distance(sample.lip) <= self.zone.radius
        clear = sample.low >= CLEAR_M
        pouring = sample.pitch < POUR
        if not np.isfinite((*sample.lip, sample.low, sample.pitch)).all():
            self.fail("missing_motion")
            return
        if self.release:
            if not clear or (pouring and not inside):
                self.fail("unresolved_after_release")
            elif pouring and self.after:
                self.fail("second_release")
            elif pouring:
                self.release = sample
                self.after = self.gain = None
            elif sample.destination:
                if (abs(sample.destination.estimate_kg) <= sample.destination.uncertainty_kg
                        and upper(sample.destination) < lower(self.arrival.destination)):
                    self.after = sample
                else:
                    self.after = None
            return
        if sample.contact:
            if self.contact is None or self.lift:
                self.events.append((tick, "contact"))
            self.contact = sample
            self.lift = self.arrival = self.excavation = None
            return
        if not self.contact:
            return
        if self.lift is None:
            if clear and not pouring and sample.source and sample.source.retained:
                self.lift = sample
                self.events.append((tick, "lift"))
            return
        if not clear:
            self.fail("interrupted_carry")
        elif pouring:
            if not inside:
                self.fail("off_zone_release")
            elif not self.arrival or tick - self.arrival.tick > 3 * FPS:
                self.fail("unverified_release")
            else:
                self.release = sample
                self.events.append((tick, "release"))
        elif sample.destination:
            if upper(sample.destination) < lower(self.lift.source):
                self.loss = True
                self.fail("load_loss")
            elif lower(sample.destination) > upper(self.lift.source) or not inside:
                self.fail("inconsistent_load_pose")
            elif sample.destination.retained:
                if not self.arrival:
                    self.events.append((tick, "arrival"))
                self.arrival = sample
            else:
                self.arrival = None
        elif self.arrival and not inside:
            self.fail("left_receiver")

    def inspect(self, *, excavation=None, gain=None):
        for result in (excavation, gain):
            if result and result["status"] == "limit":
                self.fail("limit")
        if excavation is not None:
            self.excavation = excavation
        if gain is not None:
            self.gain = gain

    def result(self, blocked=None):
        cut = self.excavation
        removed = 0.0
        if cut and cut["status"] == "measurable":
            removed = max(0.0, cut["requested_m3"] - cut["residual_m3"] - cut["uncertainty_m3"])
        gain = supported(self.gain, "gain_m3")
        reason = blocked or self.fault
        if not reason:
            if not removed:
                reason = "unresolved_cut"
            elif not self.lift:
                reason = "unconfirmed_lift"
            elif not self.release or not self.after:
                reason = "unconfirmed_dump"
            elif not gain:
                reason = "unresolved_gain"
            else:
                reason = "supported"
        volume = min(removed, gain) if reason == "supported" else 0.0
        value = volume / cut["requested_m3"] if volume else 0.0
        if reason in ("limit", "machine_clearance"):
            value = -LIMIT
        elif self.loss:
            value = -LOSS
        return dict(
            reason=reason, excavation=cut, deposit=self.gain, dig_m3=removed,
            lift_confirmed=self.lift is not None, gain_m3=gain, transfer_m3=volume,
            value=float(value), events=self.events,
        )


def potential(distance, retained):
    approach = APPROACH / (1 + distance) if distance is not None else 0.0
    return approach + RETAINED * float(retained)


def feedback(previous, current, terminal):
    return (current if terminal is None else terminal) - previous
