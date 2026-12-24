"""Independent, privileged local evaluation. Run only on a finished recording."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from hma.extraction.feedback import Patch
from hma.local_cycle.driver import CALIBRATION, task
from hma.local_cycle.environment import PHYSICS_DEVICES, digest, matches_trace, write
from hma.local_cycle.evidence import Receiver
from hma.world.dig import FPS, Dig
from hma.world.verify import _impacts, verify


def profile(patch, x, y):
    c, s = np.cos(patch.swing_rad), np.sin(patch.swing_rad)
    r = c * x + s * y
    side = -s * x + c * y - patch.side_m
    end = np.maximum(0, np.maximum(patch.near_m - r, r - patch.far_m))
    bank = np.maximum(0, np.abs(side) - patch.width_m / 2)
    return np.maximum(0, patch.depth_m - 0.4 * np.hypot(end, bank))


def local(world, patch, zone, assigned):
    dx = world._dx
    axis = (np.arange(len(world.height)) + 0.5) * dx - 10
    x, y = axis[:, None], axis[None, :]
    target = profile(patch, x, y)
    area = target > 0
    receiver = zone.distance((x, y)) <= zone.radius
    kg = world.soil.density * dx**2
    world.index = assigned
    world._restore(0)
    bed = world.height.astype(float)
    initial = bed + world.compaction
    if np.any(world.inventory) or world.airborne:
        raise ValueError("Material moved during empty calibration")
    inventory = world._frames[:, -12:-8]
    pickup = outside = lift = carry = released = landed = 0.0
    damage = overdig = eligible = ambiguous = 0.0
    start = end = None
    flight = set()
    for i in range(assigned + 1, len(world._frames)):
        a, b = world._cut_offsets[i : i + 2]
        cells = world._cut_cells[a:b]
        amount = world._cut_kg[a:b]
        inside = area.ravel()[cells]
        pickup += float(amount[inside].sum())
        outside += float(amount[~inside].sum())
        world.index = i
        world._restore(i - 1)
        a, b = world._offsets[i : i + 2]
        changed = world._cells[a:b]
        change = world.height.ravel()[changed] - bed.ravel()[changed]
        profile_depth = target.ravel()[changed]
        wrong = (profile_depth == 0) & ~receiver.ravel()[changed]
        damage = max(damage, float(abs(change[wrong]).max(initial=0)))
        excess = (-change - profile_depth)[profile_depth > 0]
        overdig = max(overdig, float(excess.max(initial=0)))
        mj.mj_fwdKinematics(world.model, world.data)
        lip = world.data.site("bucket_tip").xpos
        held = max(0.0, inventory[i, 1] - outside)
        above = lip[2] >= 0.4
        spill, dump = inventory[i, 2:] - inventory[i - 1, 2:]
        over = zone.distance(lip) <= zone.radius
        prior_load = eligible
        eligible = max(0.0, eligible - spill - dump) if above else 0.0
        if above and lip[1] < 0 and held > 0:
            eligible = held
            lift = max(lift, held)
            if start is None:
                start = i
        if above and over:
            carry = max(carry, eligible)
        p, q, r = world._packet_offsets[i - 1 : i + 2]
        prior, current = world._slots[p:q], world._slots[q:r]
        if len(prior):
            gone = prior[~np.isin(prior, current)]
            _, points, masses = _impacts(world, i)
            valid = np.isin(gone, list(flight)) & (zone.distance(points.T) <= zone.radius)
            if valid.any():
                landed += float(masses[valid].sum())
                end = i
            flight.difference_update(gone)
        if above and over and dump > 0 and prior_load > 0:
            linked = max(0.0, dump - max(0.0, inventory[i - 1, 1] - prior_load) - amount.sum())
            released += linked
            born = ~np.isin(current, prior)
            ambiguous += min(world._packets[q:r, 3][born].sum(), max(0, spill + dump - linked))
            flight.update(current[born])
    change = world.height.astype(float) + world.compaction - initial
    cut = float(np.minimum(-change[area], target[area]).sum() * kg)
    gain = float(change[receiver].sum() * kg)
    displaced = float(np.linalg.norm(world._frames[:, :2], axis=1).max())
    supported = max(0, min(pickup, cut, lift, carry, released, landed - ambiguous, gain))
    return dict(
        pickup_kg=pickup, outside_pickup_kg=outside, profile_kg=cut,
        raised_kg=float(lift), carried_to_zone_kg=float(carry),
        released_over_zone_kg=float(released),
        flight_into_zone_kg=landed, net_gain_kg=gain, linked_kg=float(supported),
        ambiguous_flight_kg=float(ambiguous),
        peak_outside_change_m=damage, peak_overdig_m=overdig, parked_motion_m=displaced,
        lift_tick=start, last_landing_tick=end, spilled_kg=float(inventory[-1, 2]),
        final_load_kg=float(inventory[-1, 1]), airborne_kg=float(world.airborne),
        within_limits=bool(damage <= patch.outside_m and overdig <= patch.overdig_m
                           and displaced <= 0.05),
    )


def evaluate(path, *, physics_device="cpu"):
    report = json.loads((path / "result.json").read_text())
    if report["status"] != "terminated" or any(
        digest(path / name) != wanted for name, wanted in report["sha256"].items()
    ):
        raise ValueError("Incomplete or changed attempt")
    trial = path / "trial.npz"
    replay = verify(trial)
    if not matches_trace(report["reference"], replay, physics_device):
        raise ValueError("Recording and requested physics provenance disagree")
    world = Dig(replay=trial)
    case = report["case"]
    patch, zone = task(world.job.specification(), case["practice"])
    if (world.job.seed != case["site"] or world.job.sensor_seed != case["seed"]
            or world.job.split != "train" or world.ideal
            or patch != Patch(**report["patch"]) or zone != Receiver(**report["zone"])
            or report["calibration_ticks"] != CALIBRATION
            or len(world.commands) != report["ticks"] or world.commands[:, 4:].any()):
        raise ValueError("Trial does not match the parked development assignment")
    score = local(world, patch, zone, CALIBRATION)
    valid = not replay["failures"] and not replay["inspect_wall"]
    useful = bool(valid and score["within_limits"] and score["linked_kg"] > 0
                  and report["result"]["transfer_m3"] > 0)
    verified_s = None
    if useful:
        tick = max(score["last_landing_tick"], report["first_supported"]["tick"])
        verified_s = (tick - CALIBRATION) / FPS
    result = dict(valid=valid, local=score, replay=replay,
                  useful=useful, verified_assignment_s=verified_s,
                  receipt_sha256=digest(path / "result.json"))
    write(path / "evaluation.json", result)
    print(json.dumps(dict(valid=valid, **score), allow_nan=False))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--physics-device", choices=PHYSICS_DEVICES, default="cpu")
    evaluate(**vars(parser.parse_args()))
