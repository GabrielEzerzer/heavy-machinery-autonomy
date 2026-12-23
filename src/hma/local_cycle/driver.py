"""One parked task in the settled sensor frame. The policy controls all four targets."""

from dataclasses import astuple, replace

import numpy as np

from hma.extraction.control import HIGH, LOW, READY, ROW
from hma.extraction.feedback import Patch, measure, weigh
from hma.extraction.skill import Attempt
from hma.local_cycle.evidence import CLEAR_M, Receiver, Sample, Transfer, deposit, potential
from hma.machine.kinematics import BOOM_PIVOT, forward_kinematics
from hma.world.dig import FPS, _target
from hma.world.memory import CELL, CURRENT, DISTURBED, HALF, UNKNOWN

RATE = np.array([0.025, 0.020, 0.035, 0.045])
DUMP_DEG = 65
DECISIONS = 30 * FPS
GRID = 6
SIZE = 23 + ROW * FPS + 2 * GRID**2 * 9
CALIBRATION = 14 * FPS
DESTINATION_TICK = round(7.5 * FPS)


def assignment(spec):
    return Patch(
        np.radians(spec["swing_deg"]),
        spec["near_m"],
        spec["far_m"],
        spec["side_offset_m"],
        spec["width_m"],
        -spec["floor_m"],
        spec["grade_tolerance_m"],
        spec["grade_tolerance_m"],
    )


def task(spec, practice):
    if practice not in ("normal", "shallow"):
        raise ValueError("Unknown practice")
    patch = assignment(spec)
    if practice == "shallow":
        patch = replace(patch, depth_m=min(0.13, patch.depth_m))
    angle, side = np.radians(DUMP_DEG), BOOM_PIVOT[1]
    c, s = np.cos(angle), np.sin(angle)
    zone = Receiver(4.65 * c - side * s, 4.65 * s + side * c, 1.35)
    if zone.y - zone.radius <= spec["receive_above_y_m"]:
        raise ValueError("Receiver outside assignment")
    return patch, zone


def carry(swing):
    return _target(swing, 3.4, 1.7, 167)


def calibration(swing):
    ready = np.r_[0, READY]
    dest, source = carry(DUMP_DEG), carry(swing)
    q = ready
    for seconds, end in ((1, ready), (4.5, dest), (2, dest), (4.5, source), (2, source)):
        for row in np.linspace(q, end, round(seconds * FPS) + 1)[1:]:
            yield np.r_[row, 0, 0]
        q = end


def targets(previous, action):
    action = np.asarray(action)
    if action.shape != (4,) or not np.isfinite(action).all() or np.max(abs(action)) > 1:
        raise ValueError("Expected four bounded increments")
    q = previous[:4] + RATE * action
    return np.r_[np.clip(q, np.r_[-np.pi, LOW], np.r_[np.pi, HIGH]), 0, 0]


def grids(patch, zone):
    a = (np.arange(GRID) + 0.5) / GRID - 0.5
    u, v = np.meshgrid(a, a, indexing="ij")
    along = (patch.near_m + patch.far_m) / 2 + u * (patch.far_m - patch.near_m)
    across = patch.side_m + v * patch.width_m
    c, s = np.cos(patch.swing_rad), np.sin(patch.swing_rad)
    x = np.stack((along * c - across * s, zone.x + 2 * zone.radius * u))
    y = np.stack((along * s + across * c, zone.y + 2 * zone.radius * v))
    return tuple(np.floor((p + HALF) / CELL).astype(int) for p in (x, y))


def read(view, index):
    """These cells of a whole map, or of the memory itself as it is now."""
    if isinstance(view, dict):
        return {key: view[key][index] for key in ("state", "seen_s", "height", "sigma")}
    return view.sample(index)


def surfaces(index, before, view, depth, now):
    part = read(view, index)
    state = part["state"]
    age = now - part["seen_s"]
    known = (state != 0) & np.isfinite(age) & (age >= 0)
    original = before["state"][index] == CURRENT
    target = before["height"][index].copy()
    target[0] -= depth
    return np.stack((
        np.where(known, part["height"], 0) / 0.25,
        np.where(known, part["sigma"], 0) / 0.05,
        np.where(known, np.minimum(age, 30) / 10, 0),
        known,
        known & (state == CURRENT) & (age <= 1),
        state == DISTURBED,
        np.where(original, target, 0) / 0.25,
        np.where(original, before["sigma"][index], 0) / 0.05,
        original,
    ), axis=-1).ravel()


def history(control, identifier):
    rows = np.zeros((FPS, ROW), np.float32)
    for i, (row, goal) in enumerate(reversed(control.history)):
        rows[i, :-1] = row
        rows[i, -1] = goal == identifier
        rows[i, 30:34] /= np.pi
        rows[i, -4:-2] -= control.history[-1][0][-2]
    return rows.ravel()


class MarginReference:
    """Reobserve stale border columns only while the whole tool remains clear."""

    def __init__(self, initial, border, ring, start_s, allowance):
        self.start_s = start_s
        self.allowance = allowance
        age = start_s - initial["seen_s"]
        known = (initial["state"] == CURRENT) & np.isfinite(age)
        self.check = np.nonzero(ring & known & (age >= 0) & (age <= 1))
        self.reference = initial["height"][self.check]
        self.cells = np.nonzero(border & known & (age > 1))
        self.prior = initial["height"][self.cells]
        self.pending = np.isfinite(self.prior)
        self.first = np.full(self.prior.shape, -np.inf)
        self.height = np.zeros_like(self.prior)
        self.raw = np.zeros_like(self.prior)
        self.closed = False

    def observe(self, view, floor, now, low, contact):
        if contact or not low >= CLEAR_M:
            self.closed = True
        if self.closed or not self.pending.any() or now <= self.start_s:
            return []
        part = read(view, self.cells)
        self.pending &= part["state"] == CURRENT
        times, height, sigma = part["seen_s"], part["height"], part["sigma"]
        usable = (
            self.pending & (times > self.start_s) & (times <= now) & (now - times <= 1)
            & (times > self.first) & (sigma >= 0) & (sigma <= self.allowance)
            & np.isnan(floor[self.cells])
        )
        if not usable.any():
            return []
        part = read(view, self.check)
        seen = part["seen_s"]
        delta = part["height"] - self.reference
        stable = delta[
            (part["state"] == CURRENT) & np.isfinite(delta)
            & (seen > self.start_s) & (seen <= now) & (now - seen <= 1)
        ]
        if len(stable) < 200:
            return []
        offset = float(np.median(stable))
        if abs(offset) >= 0.03 or np.percentile(abs(stable - offset), 90) >= 0.04:
            return []
        aligned = height - offset
        self.pending &= ~usable | (abs(aligned - self.prior) <= self.allowance)
        usable &= self.pending
        fresh_pair = usable & (now - self.first <= 1)
        new = usable & ~fresh_pair
        self.first[new] = times[new]
        self.height[new] = aligned[new]
        self.raw[new] = height[new]
        acquired = []
        for i in np.flatnonzero(fresh_pair):
            self.pending[i] = False
            if abs(self.height[i] - aligned[i]) > self.allowance:
                continue
            ij = tuple(int(axis[i]) for axis in self.cells)
            z = max(self.prior[i], self.height[i], self.raw[i], aligned[i], height[i])
            floor[ij] = z - self.allowance
            acquired.append(dict(cell=ij, first_s=float(self.first[i]), seen_s=float(times[i]),
                                 raw_m=[float(self.raw[i]), float(height[i])],
                                 offsets_m=[float(self.raw[i] - self.height[i]), offset],
                                 floor_m=float(floor[ij])))
        return acquired


class Driver(Attempt):
    def calibrate(self):
        rows = tuple(self.samples)
        if (self.tool is None or self.onboard._history[-1][3]
                or self.tool.points[:, 2].min() + self.memory.lift_m < CLEAR_M
                or weigh(rows, rows, self.tick / FPS) is None):
            raise RuntimeError("Missing quiet, clear empty reference")
        return rows

    def begin(self, patch, zone, empty_destination):
        self.empty_source, self.empty_destination = self.calibrate(), empty_destination
        self.assign(1, patch)
        age = self.start / FPS - self.before["seen_s"]
        stale = ~np.isfinite(age) | (age < 0) | (age > 1)
        initial = self.before
        self.before = dict(initial, state=np.where(stale, UNKNOWN, initial["state"]))
        self.floor[stale] = np.nan
        self.zone = zone
        self.transfer = Transfer(zone)
        self.grid = grids(patch, zone)
        self.area, border, ring = patch.regions()
        self.margin = MarginReference(initial, border, ring, self.start / FPS, patch.outside_m)
        self.bite = replace(
            patch, near_m=max(patch.near_m, patch.far_m - 1.4),
            width_m=min(patch.width_m, 0.85),
        )
        self.pre = self.pre_s = None
        self.last_cut_s = None
        self.log = []
        self.update_evidence()

    def move(self, action):
        self.command = targets(self.command, action)
        self.nominal._place(self.command[:4])
        try:
            self.clearance.check(self.nominal.data)
        except RuntimeError:
            self.blocked = "machine_clearance"
            self.command = self.hold()
        self.issued_for = self.goal
        return self.command.copy()

    def update_evidence(self):
        now = self.tick / FPS
        if self.tool is None or self.onboard._history[-1][3]:
            raise RuntimeError("Missing pose or parked frame invalid")
        _, q, level, _ = self.onboard._history[-1]
        self.lip = level @ forward_kinematics(q)[0] + [0, 0, self.memory.lift_m]
        low = float(self.tool.points[:, 2].min() + self.memory.lift_m)
        index = np.floor((self.lip[:2] + HALF) / CELL).astype(int)
        contact = False
        if (index >= 0).all() and (index < len(self.area)).all():
            ij = tuple(index)
            contact = bool(
                self.area[ij] and self.before["state"][ij] == CURRENT
                and self.lip[2] <= self.before["height"][ij] + 0.05
            )
        acquired = self.margin.observe(self.memory, self.floor, now, low, contact)
        source = weigh(self.samples, self.empty_source, now)
        dest = weigh(self.samples, self.empty_destination, now)
        sample = Sample(self.tick, tuple(self.lip), low, self.tool.pitch, contact, source, dest)
        chain = self.transfer
        chain.observe(sample)
        if low < CLEAR_M and not chain.release:
            chain.excavation = None
            self.last_cut_s = None
        if not chain.arrival:
            self.pre = self.pre_s = None
        if chain.arrival is sample:
            self.pre, self.pre_s = self.memory.terrain(), now
        cut = gain = bite = None
        if self.tick % 4 == 0 and low >= CLEAR_M:
            if chain.contact and not chain.arrival and not chain.release:
                view = self.memory.terrain()
                cut = measure(self.patch, self.before, view, self.last_low, now)
                if self.tick % FPS == 0:
                    bite = measure(self.bite, self.before, view, self.last_low, now)
                if cut["status"] != "insufficient_view" or not chain.excavation:
                    chain.inspect(excavation=cut)
                    self.last_cut_s = now
            if chain.release and self.pre is not None and chain.release.tick < self.tick:
                gain = deposit(self.zone, self.pre, self.memory.terrain(), self.pre_s,
                               chain.release.tick / FPS, now, self.patch.outside_m,
                               chain.release.lip)
                chain.inspect(gain=gain)
        if chain.fault == "limit":
            self.blocked = "limit"
        self.log.append(dict(
            tick=self.tick, lip=self.lip.tolist(), low_m=low, pitch_rad=self.tool.pitch,
            contact=contact, margin_acquired=acquired, source=astuple(source) if source else None,
            destination=astuple(dest) if dest else None, cut=cut, gain=gain,
            prior_s=self.pre_s, cut_inspection_s=self.last_cut_s, diagnostic_bite=bite,
        ))

    def observe(self):
        patch, zone = self.patch, self.zone
        c, s = np.cos(patch.swing_rad), np.sin(patch.swing_rad)
        x, y, z = self.lip
        r = patch.far_m - 0.2
        entry = np.array([r * c - patch.side_m * s, r * s + patch.side_m * c])
        ij = tuple(np.floor((entry + HALF) / CELL).astype(int))
        known = self.before["state"][ij] == CURRENT
        dz = z - self.before["height"][ij] if known else 0
        self.distance = float(np.linalg.norm(np.r_[entry - self.lip[:2], dz])) if known else None
        self.progress = potential(self.distance, self.transfer.lift is not None
                                  and self.transfer.release is None and not self.transfer.fault)
        head = np.r_[
            (self.tick - self.start) / DECISIONS, x / 6, y / 6, z / 2,
            self.tool.pitch / np.pi, (entry - self.lip[:2]) / 3, dz, known,
            (zone.x - x) / 6, (zone.y - y) / 6, zone.radius / 2,
            patch.swing_rad, patch.near_m / 6, patch.far_m / 6, patch.side_m, patch.width_m,
            patch.depth_m / 0.25, patch.overdig_m / 0.05, patch.outside_m / 0.05,
            self.transfer.lift is not None, self.transfer.arrival is not None,
            self.transfer.release is not None,
        ]
        grid = surfaces(self.grid, self.before, self.memory, patch.depth_m, self.tick / FPS)
        obs = np.r_[head, history(self.control, self.goal) / 8, grid / GRID]
        obs = obs.astype(np.float32)
        if obs.shape != (SIZE,) or not np.isfinite(obs).all():
            raise ValueError("Invalid local observation")
        return obs
