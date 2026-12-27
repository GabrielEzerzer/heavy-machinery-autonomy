"""Collect or repeat a batch of scripted trials. The optional learner predicts measured rates."""

import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from time import perf_counter

import numpy as np

from hma.world import scoring
from hma.world.dig import FPS, schedule
from hma.world.material import SOILS
from hma.world.scenario import Scenario
from hma.world.sensors import vector
from hma.world.trials import Trials, _read_inputs


class _Forecast:
    """Time a supervised update per second on sensor data only. No output drives the machine."""

    def __init__(self):
        rng = np.random.default_rng(0)
        self.hidden = rng.normal(0, 0.1, (36, 64)).astype(np.float32)
        self.output = rng.normal(0, 0.1, (64, 6)).astype(np.float32)
        self.x, self.y = [], []
        self.losses = []

    def collect(self, before, action, after):
        self.x.append(np.column_stack(([vector(p) for p in before], action)).astype(np.float32))
        self.y.append(np.stack([vector(p)[6:12] for p in after]))
        if len(self.x) == FPS:
            self.update()

    def update(self):
        if not self.x:
            return
        x, y = np.vstack(self.x), np.vstack(self.y)
        h = np.tanh(x @ self.hidden)
        error = h @ self.output - y
        self.losses.append(float(np.mean(error**2)))
        scale = 0.02 / len(x)
        self.hidden -= scale * (x.T @ ((error @ self.output.T) * (1 - h**2)))
        self.output -= scale * (h.T @ error)
        self.x.clear()
        self.y.clear()


def run(env, jobs, actions, *, claimed=None, learn=False, record=False):
    """Time reset through scoring. Sample held mass at the reference swing times."""
    if learn and any(job.split != "train" for job in jobs):
        raise ValueError("Learning requires training sites")
    learner = _Forecast() if learn else None
    _, stages = schedule()
    markers = {stages.index(f"Swing {i}") for i in (1, 2)}
    loads = []
    start = perf_counter()
    before = env.reset(jobs, record=record)
    for action in actions:
        after = env.step(action)
        if env.tick in markers:
            loads.append(env._terrain.tool.inventory.numpy()[:, 1].tolist())
        if learner is not None:
            learner.collect(before, action, after)
        before = after
    if learner is not None:
        learner.update()
    results = env.finish(claimed=claimed)
    elapsed = perf_counter() - start
    return dict(
        held_at_reference_swings_kg=loads,
        seconds=elapsed,
        decisions_per_s=env.tick * env.count / elapsed,
        decisions=env.tick * env.count,
        updates=len(learner.losses) if learn else 0,
        mean_training_mse=float(np.mean(learner.losses)) if learn and learner.losses else None,
        results=results,
    )


def _compare_trace(path, env):
    """Report the first differing channel of a same-device rerun without another archive."""
    with np.load(path, allow_pickle=False) as data:
        if not np.array_equal(data["signals"], env._signals):
            return "signals"
        legacy = not any("_cut_" in name for name in data.files)
        for i, trace in enumerate(env._traces):
            for key, actual in trace.arrays(env._results[i]).items():
                if legacy and key.startswith("cut_"):
                    continue
                name = f"w{i}_{key}"
                if name not in data or not np.array_equal(data[name], actual):
                    return name
        if "mean_velocity" in data and not np.array_equal(data["mean_velocity"], env._velocities):
            return "mean_velocity"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs", type=Path, help="new command archive, or an existing one for replay"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--record", action="store_true", help="include original states for independent verification"
    )
    parser.add_argument("--replay", action="store_true")
    parser.add_argument(
        "--learn", action="store_true", help="time rate prediction on training sites"
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--count", type=int)
    parser.add_argument("--split", choices=("train", "validation", "test"))
    parser.add_argument("--material", choices=SOILS)
    parser.add_argument("--dx", type=float)
    parser.add_argument("--hz", type=int)
    parser.add_argument("--camera", action="store_true")
    parser.add_argument("--challenge", action="store_true")
    args = parser.parse_args()
    compare = False
    if args.replay:
        if (
            args.record
            or args.challenge
            or args.camera
            or any(
                x is not None
                for x in (args.count, args.seed, args.material, args.split, args.dx, args.hz)
            )
        ):
            parser.error("Replay takes the configuration and commands from the archive")
        try:
            archive = _read_inputs(args.inputs)
            config, jobs, actions, claimed = archive.inputs
        except ValueError as error:
            parser.exit(1, f"{error}\n")
        compare = archive.trace_device == args.device
    else:
        if args.inputs.exists():
            parser.error("Choose an unused archive path")
        start = args.seed or 0
        count = args.count if args.count is not None else 1
        if count < 1:
            parser.error("Expected a positive world count")
        jobs = [
            Scenario(i, args.split or "train", args.material or "sand")
            for i in range(start, start + count)
        ]
        config = dict(count=count, material=jobs[0].material, camera=args.camera)
        if args.dx is not None:
            config["dx"] = args.dx
        if args.hz is not None:
            config["hz"] = args.hz
        actions = np.stack([j.commands(challenge=args.challenge) for j in jobs], axis=1)
        claimed = None
    if args.learn and any(j.split != "train" for j in jobs):
        parser.error("Learning requires training sites")
    with redirect_stdout(sys.stderr):
        env = Trials(device=args.device, **config)
        try:
            report = run(
                env, jobs, actions, claimed=claimed, learn=args.learn, record=args.record or compare
            )
            if args.replay:
                report["original_attempt"] = archive.original_attempt
                report["trace_compared"] = compare
                report["results_source"] = "command_rerun"
                report["scoring"] = scoring.comparison(archive.recorded_rule, env._scoring)
            if compare:
                report["first_different_channel"] = _compare_trace(args.inputs, env)
        finally:
            env.close()
            if not args.replay:
                env.save_inputs(args.inputs)
    report.update(
        jobs=[j.parameters() for j in jobs],
        dx=env.dx,
        hz=env.hz,
        camera=env.camera,
        device=env.device,
    )
    print(json.dumps(report, allow_nan=False, indent=2))
    if report.get("first_different_channel") is not None:
        parser.exit(1, "Rerun differs from recorded state evidence\n")
    if any(row["inspect_contact"] for row in report["results"]):
        parser.exit(1, "Inspect contact before accepting this run\n")


if __name__ == "__main__":
    main()
