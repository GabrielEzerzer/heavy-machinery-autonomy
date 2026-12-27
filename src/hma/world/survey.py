"""Record a scripted cut with onboard depth, rebuild the ground from the log and check it.

The recording splits what the machine received from what the simulator knows. Reconstruction opens
only the observations. The evaluator replays the separate trial archive for the true ground.
"""

import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from time import perf_counter

import numpy as np

from hma.machine.kinematics import forward_kinematics
from hma.machine.render import write_png
from hma.world.dig import FPS, Dig, _target, schedule
from hma.world.memory import CELL, CURRENT, DISTURBED, HALF, Memory, change
from hma.world.onboard import Onboard
from hma.world.scenario import Scenario
from hma.world.trials import Trials

CASES = ("cut", "raised", "parked")
CHECKS = ("hidden", "early", "tilted")
EARLY_S, TILTED_RAD = 1 / 16, np.radians(0.5)
CLEAR_M = 0.4
WAIT_S = 5
PATCH_MARGIN_M = 0.5
CHANGED_M, SAME_M = 0.05, 0.02
FLAG_SIGMAS = 2
GOALS = {
    "compared_share": (">=", 0.7),
    "height_p95_m": ("<=", 0.05),
    "height_within_2_sigma": (">=", 0.9),
    "false_change_share": ("<=", 0.02),
    "missed_change_share": ("<=", 0.1),
    "undetected_change_share": ("<=", 0.1),
}
_SIGNALS = ("joint", "track", "velocity", "pressure", "gyro", "specific_force", "timestamp")
_CAMERA = ("camera_matrix", "camera_pose")


def checkpoints(waited=0):
    """Decision counts before entry, after the dump and after swinging back.

    The script starts late by the ticks it waited for the map.
    """
    _, stages = schedule()
    return {
        name: waited + len(stages) - stages[::-1].index(stage)
        for name, stage in (("before", "Reach 1"), ("away", "Dump 1"), ("after", "Return 1"))
    }


def commands(job, case):
    """Keep the scripted timing. Lift the bucket clear of the ground, or hold the start pose."""
    rows = job.commands()[: checkpoints()["after"]]
    if case == "parked":
        rows[:] = rows[0]
    if case == "raised":
        onboard = Onboard()
        for row in rows:
            short = CLEAR_M - onboard.bucket(row[:4])[:, 2].min()
            if short > 0:
                (reach, _, height), _ = forward_kinematics(np.r_[0, row[1:4]])
                pitch = np.degrees(row[1:4].sum())
                row[:4] = _target(np.degrees(row[0]), reach, height + short, pitch)
    return rows


def record(directory, job, case, **settings):
    """Write one trial archive for the evaluator and one observation log for the machine.

    The arm holds still after the scripted settling until the map has started, for at most WAIT_S.
    """
    env = Trials(material=job.material, camera=True, depth=True, **settings)
    log = {key: [] for key in (*_SIGNALS, "camera_time_s", "depth_time_s", "exposure")}
    images, pictures = [], {}
    marks = {tick: name for name, tick in checkpoints().items()}
    onboard, settle = Onboard(), schedule()[1].count("Settle")
    waited = 0

    def keep(packet):
        if not images or packet["depth_time_s"] != log["depth_time_s"][-1]:
            images.append(packet["depth_mm"])
        for key in (*_SIGNALS, "camera_time_s", "depth_time_s"):
            log[key].append(packet[key])
        log["exposure"].append(len(images) - 1)
        if env.tick - waited in marks:
            pictures["rgb_" + marks[env.tick - waited]] = packet["rgb"]

    directory.mkdir(parents=True, exist_ok=True)
    try:
        (packet,) = env.reset([job], record=True)
        keep(packet)
        onboard.update(packet)
        rows = commands(job, case)
        for action in rows[:settle]:
            (packet,) = env.step([action])
            keep(packet)
            onboard.update(packet)
        while onboard.start_s is None and waited < WAIT_S * FPS:
            waited += 1
            (packet,) = env.step([rows[0]])
            keep(packet)
            onboard.update(packet)
        for action in rows[settle:]:
            (packet,) = env.step([action])
            keep(packet)
        env.finish()
    finally:
        env.close()
        env.save_inputs(directory / "trial.npz")
        with (directory / "observations.npz").open("xb") as stream:
            np.savez_compressed(
                stream,
                depth_mm=images,
                waited=waited,
                **{key: packet[key] for key in _CAMERA},
                **{key: np.array(value) for key, value in log.items()},
                **pictures,
            )


def _waited(path):
    with np.load(path, allow_pickle=False) as data:
        return int(data["waited"]) if "waited" in data else 0


def packets(path, check=None):
    """Yield the delivered packets again. Colour is kept only at the checkpoints.

    A check spoils the log. "hidden" repeats the last image before the cut until the dump ends.
    "early" stamps each exposure one frame before it happened. "tilted" reports the mount 0.5
    degrees nose down.
    """
    if check is not None and check not in CHECKS:
        raise ValueError(f"Unknown check {check}")
    with np.load(path, allow_pickle=False) as data:
        log = {key: data[key] for key in data.files if not key.startswith("rgb_")}
    marks = checkpoints(_waited(path))
    exposures, times = log["exposure"], log["depth_time_s"]
    if check == "hidden":
        exposures, times = exposures.copy(), times.copy()
        blind = slice(marks["before"] + 1, marks["away"] + 1)
        exposures[blind], times[blind] = exposures[marks["before"]], times[marks["before"]]
    if check == "early":
        times = times - EARLY_S
    pose = log["camera_pose"]
    if check == "tilted":
        c, s = np.cos(TILTED_RAD), np.sin(TILTED_RAD)
        pose = np.column_stack([pose[:, :3] @ [[1, 0, 0], [0, c, s], [0, -s, c]], pose[:, 3]])
    for tick, exposure in enumerate(exposures):
        yield {
            **{key: log[key][tick] for key in _SIGNALS},
            "camera_matrix": log["camera_matrix"],
            "camera_pose": pose,
            "camera_time_s": float(log["camera_time_s"][tick]),
            "depth_time_s": float(times[tick]),
            "depth_mm": log["depth_mm"][exposure],
        }


def rebuild(path, *, check=None):
    """Return the terrain estimate at each checkpoint using the observation log alone."""
    onboard, memory = Onboard(), Memory()
    waited = _waited(path)
    marks = {tick: name for name, tick in checkpoints(waited).items()}
    views = {}
    start = perf_counter()
    for tick, packet in enumerate(packets(path, check)):
        tool, exposure = onboard.update(packet)
        if tool is not None:
            memory.touch(tool)
        if exposure is not None:
            memory.fuse(exposure)
        if tick in marks:
            views[marks[tick]] = memory.terrain()
    return views, {
        "map_start_s": onboard.start_s,
        "waited_s": waited / FPS,
        "refused": dict(onboard.refused),
        "settled_m": memory.lift_m,
        "stacked_columns": memory.stacked(),
        "ms_per_packet": 1000 * (perf_counter() - start) / (tick + 1),
    }


class Truth:
    """True ground sampled at map columns. Only the evaluator may build one."""

    def __init__(self, path, start_s, waited=0):
        self._replay = Dig(replay=path)
        self.job = self._replay.job
        self._step(round(start_s * FPS))
        base = self._replay.data.body("base")
        self._turn, self.origin = base.xmat.reshape(3, 3).copy(), base.xpos.copy()
        self.ground, self.base = {}, {}
        for name, tick in checkpoints(waited).items():
            self._step(tick)
            self.ground[name] = self._replay.height.copy()
            shift = self._turn.T @ (base.xpos - self.origin)
            turn = self._turn.T @ base.xmat.reshape(3, 3)
            self.base[name] = {
                "shift_m": shift.tolist(),
                "turn_deg": float(np.degrees(np.arccos(min(1, (np.trace(turn) - 1) / 2)))),
            }

    def _step(self, tick):
        if tick > self._replay.index:
            self._replay.step(tick - self._replay.index)

    def world(self, height):
        axis = (np.arange(len(height)) + 0.5) * CELL - HALF
        x, y = np.meshgrid(axis, axis, indexing="ij")
        points = np.stack([x, y, np.nan_to_num(height)], axis=-1)
        return points @ self._turn.T + self.origin

    def sample(self, name, xy):
        ground = self.ground[name]
        n = len(ground)
        index = np.clip(xy * n / 20 + n / 2 - 0.5, 0, n - 1.001)
        i = index.astype(int)
        f = index - i
        a, b = i[..., 0], i[..., 1]
        u, v = f[..., 0], f[..., 1]
        return (1 - u) * ((1 - v) * ground[a, b] + v * ground[a, b + 1]) + u * (
            (1 - v) * ground[a + 1, b] + v * ground[a + 1, b + 1]
        )

    def patch(self):
        """The assigned trench floor plus a margin, chosen before any estimate is made."""
        job = self.job.specification()
        xyz = self.world(np.zeros((round(2 * HALF / CELL),) * 2))
        angle = np.radians(job["swing_deg"])
        c, s = np.cos(angle), np.sin(angle)
        reach = c * xyz[..., 0] + s * xyz[..., 1]
        side = -s * xyz[..., 0] + c * xyz[..., 1] - job["side_offset_m"]
        return (
            (reach > job["near_m"] - PATCH_MARGIN_M)
            & (reach < job["far_m"] + PATCH_MARGIN_M)
            & (np.abs(side) < job["width_m"] / 2 + PATCH_MARGIN_M)
        )


def _errors(error, sigma):
    if not error.size:
        return {}
    return {
        "bias_m": float(error.mean()),
        "rmse_m": float(np.sqrt(np.mean(error**2))),
        "p95_m": float(np.percentile(np.abs(error), 95)),
        "within_2_sigma": float(np.mean(np.abs(error) < 2 * sigma)),
        "beyond_3_sigma": float(np.mean(np.abs(error) > 3 * sigma)),
    }


def evaluate(truth, views, area):
    """Score every column in the area. Unknown columns are counted and never dropped."""
    report = {"columns": int(area.sum())}
    for name, view in views.items():
        state, height = view["state"][area], view["height"]
        world = truth.world(height)
        error = (world[..., 2] - truth.sample(name, world[..., :2]))[area]
        current = state == CURRENT
        anywhere = view["state"] == CURRENT
        gap = np.abs(world[..., 2] - truth.sample(name, world[..., :2]))[anywhere]
        report[name] = {
            "current_share": float(current.mean()),
            "disturbed_share": float((state == DISTURBED).mean()),
            **_errors(error[current], view["sigma"][area][current]),
            "wrong_by_50mm_share": float(np.mean(np.abs(error[current]) > CHANGED_M))
            if current.any()
            else None,
            "everywhere": {
                "current_columns": int(anywhere.sum()),
                "wrong_by_50mm_share": float(np.mean(gap > CHANGED_M)) if gap.size else None,
                "p95_m": float(np.percentile(gap, 95)) if gap.size else None,
            },
        }
    xy = truth.world(np.zeros_like(area, dtype=float))[..., :2]
    actual = (truth.sample("after", xy) - truth.sample("before", xy))[area]
    delta, sigma = (a[area] for a in change(views["before"], views["after"]))
    compared = np.isfinite(delta)
    flagged = compared & (np.abs(delta) > np.maximum(CHANGED_M, FLAG_SIGMAS * np.nan_to_num(sigma)))
    changed, same = np.abs(actual) >= CHANGED_M, np.abs(actual) < SAME_M
    found = flagged & (delta * actual > 0)

    def share(part, whole):
        return float(part.sum() / whole.sum()) if whole.any() else None

    report["change"] = {
        "compared_share": float(compared.mean()),
        "changed_columns": int(changed.sum()),
        "unchanged_columns": int(same.sum()),
        "unknown_among_changed_share": share(changed & ~compared, changed),
        "missed_change_share": share(changed & compared & ~found, changed & compared),
        "undetected_change_share": share(changed & ~found, changed),
        "false_change_share": share(same & flagged, same & compared),
        **_errors((delta - actual)[compared], sigma[compared]),
        "volume_estimated_m3": float(np.nansum(delta) * CELL**2),
        "volume_true_compared_m3": float(actual[compared].sum() * CELL**2),
        "volume_true_m3": float(actual.sum() * CELL**2),
    }
    after, row = report["after"], report["change"]
    values = {
        "compared_share": row["compared_share"],
        "height_p95_m": after.get("p95_m"),
        "height_within_2_sigma": after.get("within_2_sigma"),
        "false_change_share": row["false_change_share"],
        "missed_change_share": row["missed_change_share"],
        "undetected_change_share": row["undetected_change_share"],
    }
    report["goals"] = {
        name: None
        if values[name] is None
        else bool(values[name] >= limit if sign == ">=" else values[name] <= limit)
        for name, (sign, limit) in GOALS.items()
    }
    return report


def _paint(value, limit, colours):
    """Interpolate colours from -limit to limit and leave unknown columns grey."""
    at = np.clip(np.nan_to_num(value) / limit, -1, 1)
    rgb = np.stack([np.interp(at, [-1, 0, 1], c) for c in np.transpose(colours)], axis=-1)
    rgb[np.isnan(value)] = 90
    return rgb.astype(np.uint8)


def picture(path, truth, views, area):
    """Rows show before, away and after: camera, estimate, truth. A last row shows the change.

    Forward is up. Heights run from -0.4 m (blue) to 0.4 m (yellow). Changes run from -0.3 m
    (blue) through white to 0.3 m (red). Unknown is grey and disturbed ground is darkened.
    """
    centre = [int(axis.mean()) for axis in np.nonzero(area)]
    window = tuple(slice(max(0, c - 45), max(0, c - 45) + 90) for c in centre)
    heights = [(30, 40, 120), (70, 150, 150), (250, 230, 90)]
    changes = [(30, 60, 200), (245, 245, 245), (200, 40, 30)]
    xy = truth.world(np.zeros_like(area, dtype=float))[..., :2]
    with np.load(path.parent / "observations.npz", allow_pickle=False) as data:
        eyes = [data["rgb_" + name] for name in views]

    def tile(rgb):
        return rgb[window][::-1, ::-1].repeat(2, 0).repeat(2, 1)

    sheet = []
    for eye, (name, view) in zip(eyes, views.items(), strict=True):
        estimate = _paint(view["height"], 0.4, heights)
        estimate[view["state"] == DISTURBED] //= 2
        actual = _paint(truth.sample(name, xy) - truth.origin[2], 0.4, heights)
        sheet.append(np.concatenate([eye, tile(estimate), tile(actual)], axis=1))
    delta = change(views["before"], views["after"])[0]
    actual = truth.sample("after", xy) - truth.sample("before", xy)
    maps = [tile(_paint(d, 0.3, changes)) for d in (delta, actual)]
    sheet.append(np.concatenate([np.full_like(eyes[0], 255), *maps], axis=1))
    write_png(path, np.concatenate(sheet))


def review(directory, *, check=None):
    """Rebuild one recorded case and score it."""
    views, summary = rebuild(directory / "observations.npz", check=check)
    if len(views) < len(checkpoints()) or summary["map_start_s"] is None:
        raise ValueError("The recording ended early or the machine never stood still")
    waited = round(summary["waited_s"] * FPS)
    truth = Truth(directory / "trial.npz", summary["map_start_s"], waited)
    area = truth.patch()
    report = summary | evaluate(truth, views, area) | {"base": truth.base}
    if check is None:
        picture(directory / "map.png", truth, views, area)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m hma.world.survey", description=__doc__)
    parser.add_argument("output", type=Path, help="unused directory outside the checkout")
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--material", default="sand")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--dx", type=float, default=0.025)
    parser.add_argument("--hz", type=int, default=256)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--rebuild", action="store_true", help="score existing recordings again")
    args = parser.parse_args(argv)
    job = Scenario(args.seed, material=args.material)
    report = {}
    for case in args.cases:
        directory = args.output / case
        if not args.rebuild:
            with redirect_stdout(sys.stderr):
                record(directory, job, case, dx=args.dx, hz=args.hz, device=args.device)
        report[case] = review(directory)
        for check in CHECKS if case == "cut" else ():
            report[f"cut, {check}"] = review(directory, check=check)
    text = json.dumps(report, indent=2)
    (args.output / "report.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
