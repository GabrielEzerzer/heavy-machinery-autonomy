"""Replay a two-pass excavation without a window. Print measurements and fail on missing events."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from hma.world.dig import FPS, Dig, schedule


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


def _pass(w, number, failures):
    w.step(w._stages.index(f"Enter {number}") - w.index)
    before = w.earthwork()
    tip = w.data.site("bucket_tip").xpos
    entry = None
    steel = {}
    while w.index < w._stages.index(f"Swing {number}"):
        previous = tip.copy()
        w.step()
        travel = tip - previous
        axis = w.data.body("bucket").xmat.reshape(3, 3) @ [0.134, 0, 0.124]
        if entry is None and w.inventory[0] > before["cut_kg"]:
            scale = np.linalg.norm(axis) * np.linalg.norm(travel)
            entry = np.degrees(np.arccos(np.clip(axis @ travel / scale, -1, 1))) if scale else 180
        if w.stage.startswith("Cut") and axis @ travel <= 0:
            failures.append(f"Backward draw at frame {w.index}")
        for name in ("bucket_runner_2", "bucket_shell", "bucket_cheek_1", "bucket_cheek_2"):
            nearest, depth, fraction = _overlap(w, name)
            peak = steel.setdefault(name, {"nearest_m": 0.0, "depth_m": 0.0})
            if nearest > peak["nearest_m"]:
                peak.update(nearest_m=nearest, nearest_frame=w.index)
            if depth > peak["depth_m"]:
                peak.update(depth_m=depth, depth_frame=w.index, vertex_fraction_over_50mm=fraction)
    if entry is None or entry > 35:
        failures.append(f"Pass {number} missing or misaligned entry")
    if steel["bucket_runner_2"]["nearest_m"] > 0.05:
        failures.append(f"Pass {number} underside exceeds 50 mm")
    held = w.inventory[1]
    start_release = w.inventory[3]
    start_pile = w.earthwork()["delivered_kg"]
    peak_air = 0.0
    while w.index < w._stages.index(f"Retract {number}"):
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
    w.step(FPS)
    weight = -w.model.body_mass.sum() * w.model.opt.gravity[2]
    support = w.loads.sum() / weight
    if abs(support - 1) > 0.01:
        failures.append("Settled loads differ from machine weight by more than 1%")
    if np.any(w._frames[FPS:, -8:-6] <= 0):
        failures.append("Missing track support after settling")
    passes = [_pass(w, i, failures) for i in (1, 2)]
    w.step(w._stages.index("Drive") - w.index)
    parked = w.data.qpos[:2].copy()
    before = w.earthwork()
    drive = w._frames[w.index :]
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
    if abs(final["cut_kg"] - before["cut_kg"]) > 0.1:
        failures.append("Cutting continued during travel")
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--reference", type=Path, help="compare with a finer or accepted run")
    args = parser.parse_args()
    try:
        result = verify(args.recording)
        if args.reference:
            other = verify(args.reference)
            if other["failures"] or other["material"] != result["material"]:
                raise ValueError("Expected a passing reference on the same soil")
            result["reference_sha256"] = other["sha256"]
            values = [p["carry_kg"] for p in result["passes"]] + [result["final"]["cut_kg"]]
            baseline = [p["carry_kg"] for p in other["passes"]] + [other["final"]["cut_kg"]]
            change = np.array(values) / baseline - 1
            result["relative_change"] = dict(
                zip(("carry_1", "carry_2", "cut"), change, strict=True)
            )
            if np.any(abs(change) > 0.1):
                result["failures"].append("Carry or total cut changed by more than 10%")
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, KeyError, OSError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    if result["failures"]:
        parser.exit(1)


if __name__ == "__main__":
    main()
