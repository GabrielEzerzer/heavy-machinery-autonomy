"""Replay a development cut against the matching empty sweep. No trial archive is read."""

import argparse
import json
from collections import deque
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from hma.extraction.feedback import WINDOW, Patch, measure, weigh
from hma.world.dig import FPS, schedule
from hma.world.memory import Memory
from hma.world.onboard import Onboard
from hma.world.scenario import Scenario
from hma.world.survey import checkpoints, packets


def probe(directory, seed):
    spec = Scenario(seed).specification()
    patch = Patch(
        np.radians(spec["swing_deg"]),
        spec["near_m"],
        spec["far_m"],
        spec["side_offset_m"],
        spec["width_m"],
        -spec["floor_m"],
        spec["grade_tolerance_m"],
        spec["grade_tolerance_m"],
    )
    onboard, memory = Onboard(), Memory()
    _, stages = schedule()
    lift = len(stages) - stages[::-1].index("Lift 1")
    curl = len(stages) - stages[::-1].index("Curl 1")
    after = checkpoints()["after"]
    samples, empty = deque(maxlen=WINDOW), deque(maxlen=WINDOW)
    cut = packets(directory / "cut" / "observations.npz")
    raised = packets(directory / "raised" / "observations.npz")
    for tick, (packet, baseline) in enumerate(zip(cut, raised, strict=True)):
        samples.append(packet)
        empty.append(baseline)
        tool, exposure = onboard.update(packet)
        if tool is not None:
            memory.touch(tool)
        if exposure is not None:
            memory.fuse(exposure)
        if tick == checkpoints()["before"]:
            before = memory.terrain()
        if tick not in (lift, lift + FPS + 8, lift + 2 * FPS, checkpoints()["away"], after):
            continue
        view = memory.terrain()
        load = weigh(samples, empty, tick / FPS)
        empty_load = weigh(empty, empty, tick / FPS)
        yield dict(
            tick=tick,
            load=asdict(load) if load else None,
            empty_load=asdict(empty_load) if empty_load else None,
            bulk=measure(patch, before, view, curl / FPS, tick / FPS),
            small=measure(replace(patch, depth_m=0.01), before, view, curl / FPS, tick / FPS),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    for row in probe(args.directory, args.seed):
        print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
