"""Replay a two-pass excavation without a window. Print measurements and fail on missing events."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from hma.world.dig import FPS, Dig, schedule
from hma.world.drive import RADIUS

_RUNNERS = ("bucket_runner_1", "bucket_runner_2", "bucket_runner_3")


def _overlap(w, name):
    geom = w.data.geom(name)
    mesh = w.model.mesh(w.model.geom(name).dataid[0])
    start = mesh.vertadr[0]
    vertices = w.model.mesh_vert[start : start + mesh.vertnum[0]]
    points = vertices @ geom.xmat.reshape(3, 3).T + geom.xpos
    n = len(w.height)
    xy = points[:, :2] / w._dx + (n - 1) / 2
    if np.any((xy < -0.5) | (xy >= n - 0.5)):
        raise ValueError(f"{name} outside the bed at frame {w.index}")
    i, j = np.floor(xy + 0.5).astype(int).T
    nearest = w.height[i, j] - points[:, 2]
    xy = xy.clip(0, n - 1)
    i, j = np.minimum(xy.astype(int), n - 2).T
    u, v = xy.T - [i, j]
    h = w.height
    low = (1 - u) * h[i, j] + u * h[i + 1, j]
    high = (1 - u) * h[i, j + 1] + u * h[i + 1, j + 1]
    depth = (1 - v) * low + v * high - points[:, 2]
    return nearest.max(), depth.max(), (depth > 0.05).mean()


def _cut_source(w, tip):
    frame = w.index + 1
    change = slice(w._offsets[frame], w._offsets[frame + 1])
    cells = w._cells[change]
    h = w.height.ravel()[cells]
    mass = h.astype(float) + w.compaction.ravel()[cells]
    loss = mass - w._values[change].sum(axis=1, dtype=float)
    xy = (np.column_stack(np.unravel_index(cells, w.height.shape)) + 0.5) * w._dx - 10
    local = (loss > 0) & (np.linalg.norm(xy - tip[:2], axis=1) < 0.85)
    return h[local].max(initial=-2), loss[local].sum() * w.soil.density * w._dx**2


def _pass(w, number, failures):
    w.step(w._stages.index(f"Enter {number}") - w.index)
    before = w.earthwork()
    tip = w.data.site("bucket_tip").xpos
    entry = None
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
            surface, removed = _cut_source(w, previous)
        w.step()
        if cut > 1e-8:
            if min(tip[2], previous[2]) > surface + 0.01:
                failures.append(f"Cut above soil at frame {w.index}")
            if removed + 1e-5 < 0.9 * cut:
                failures.append(f"Cut away from bucket at frame {w.index}")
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
            x, y, z = w.particles[:, :3].T
            i, j = np.floor((np.array([x, y]) + 10) / w._dx).astype(int).clip(0, len(w.height) - 1)
            if np.any(z < w.height[i, j] - w._dx):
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


def verify(path):
    """Use recorded states and mesh geometry. Contact kernels are never called during replay."""
    w = Dig(replay=path)
    if not np.array_equal(w.commands, schedule()[0]):
        raise ValueError("Verification requires the current two-pass schedule")
    failures = []
    nq, nv = w.model.nq, w.model.nv
    displacement = np.empty(nv)
    drift = np.zeros(nv)
    for frame, (a, b) in enumerate(zip(w._frames[:-1], w._frames[1:], strict=True), 1):
        mj.mj_differentiatePos(w.model, displacement, 1.0, a[:nq], b[:nq])
        predicted = (a[nq : nq + nv] + b[nq : nq + nv]) / (2 * FPS)
        error = displacement - predicted
        drift += error
        if np.max(np.abs(error)) > 0.01 or np.max(np.abs(drift)) > 0.05:
            failures.append(f"Pose disagrees with velocity at frame {frame}")
            break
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
    with Path(path).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    with np.load(path, allow_pickle=False) as archive:
        device = archive["device"].item() if "device" in archive else "unknown"
        versions = archive["versions"].tolist() if "versions" in archive else []
    return {
        "sha256": digest,
        "device": device,
        "versions": versions,
        "material": w.material,
        "cell_m": w._dx,
        "hz": w.hz,
        "settled_weight_fraction": support,
        "passes": passes,
        "parked_displacement_m": np.linalg.norm(parked),
        "travel_m": w.data.qpos[0] - parked[0],
        "before_drive": before,
        "final": final,
        "inspect_wall": any(peak["depth_m"] > 0.05 for p in passes for peak in p["steel"].values()),
        "failures": failures,
    }


def _compare(result, other):
    if other["failures"] or other["material"] != result["material"]:
        raise ValueError("Expected a passing reference on the same soil")
    result["reference_sha256"] = other["sha256"]
    values = [p["carry_kg"] for p in result["passes"]] + [result["final"]["cut_kg"]]
    baseline = [p["carry_kg"] for p in other["passes"]] + [other["final"]["cut_kg"]]
    change = np.array(values) / baseline - 1
    result["relative_change"] = dict(zip(("carry_1", "carry_2", "cut"), change, strict=True))
    if np.any(abs(change) > 0.1):
        result["failures"].append("Carry or total cut changed by more than 10%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--reference", type=Path, help="compare with a finer or accepted run")
    args = parser.parse_args()
    try:
        result = verify(args.recording)
        if args.reference:
            _compare(result, verify(args.reference))
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, KeyError, OSError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    if result["failures"]:
        parser.exit(1)


if __name__ == "__main__":
    main()
