"""Development demonstrators. Every post-assignment target uses the policy's command path."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np

from hma.local_cycle.driver import DECISIONS, DUMP_DEG, RATE, carry
from hma.local_cycle.environment import Cycle, write
from hma.world.dig import FPS, _target

CONTROLS = ("demonstrator", "noop", "empty", "early_spill", "wrong_pile", "overcut", "lift")
CASES = (
    dict(site=19, seed=115, practice="normal"),
    dict(site=7, seed=117, practice="shallow"),
)


def demonstration(patch, name):
    if name not in CONTROLS:
        raise ValueError("Unknown control")
    swing = np.degrees(patch.swing_rad)
    source = carry(swing)
    if name == "noop":
        return np.tile(source, (DECISIONS, 1))
    dump = {"early_spill": swing, "wrong_pile": 25}.get(name, DUMP_DEG)
    height = {"empty": 0.35, "overcut": -0.32}.get(name, -min(0.10, patch.depth_m * 0.65))
    start = patch.far_m - 0.2
    end = patch.near_m + 0.2
    tip = _target(dump, 5, 1.6, 90)
    q = source
    rows = []

    def move(to, seconds):
        nonlocal q
        rows.extend(np.linspace(q, to, round(seconds * FPS) + 1)[1:])
        q = to

    move(_target(swing, 6.6, 0.42, 105), 3.5)
    move(_target(swing, start, height, 124), 2.25)
    for r in np.linspace(start, end, round(2.75 * FPS) + 1)[1:]:
        move(_target(swing, r, height, 124), 1 / FPS)
    move(_target(swing, 3.3, 0.45 if name == "empty" else 0.15, 155), 1.25)
    move(source, 2)
    if name != "lift":
        move(source, 2)
        move(carry(dump), 4.5)
        move(carry(dump), 2)
        move(tip, 2.5)
        move(tip, 1)
        move(carry(dump), 2.5)
        if name == "wrong_pile":
            move(source, 2.5)
    rows.extend([q] * (DECISIONS - len(rows)))
    return np.array(rows)


def run(path, case, name, seconds, physics_device="cpu"):
    start = monotonic()
    path.mkdir(parents=True)
    job = dict(**case, id=name)
    write(path / "request.json", dict(case=job, seconds=seconds, device=physics_device))
    env = Cycle(path, start + seconds, physics_device=physics_device)
    env.cases = iter([job])
    try:
        env.reset()
        for target in demonstration(env.driver.patch, name):
            action = np.clip((target - env.driver.command[:4]) / RATE, -1, 1)
            _, _, done, _, info = env.step(action)
            if done:
                print(info["reason"], len(env.moves), monotonic() - start, flush=True)
                return
        raise RuntimeError("Incomplete control")
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--case", type=int, choices=range(len(CASES)), default=0)
    parser.add_argument("--name", choices=CONTROLS, default="demonstrator")
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--physics-device", choices=("cpu", "cuda:0"), default="cpu")
    args = parser.parse_args()
    run(args.path, CASES[args.case], args.name, args.seconds, args.physics_device)


if __name__ == "__main__":
    main()
