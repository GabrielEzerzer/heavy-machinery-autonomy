"""Replay delivered packets and commands without physics, optionally withholding depth."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np

from hma.extraction.feedback import Patch
from hma.local_cycle.driver import CALIBRATION, DESTINATION_TICK, Driver
from hma.local_cycle.environment import digest, write
from hma.local_cycle.evidence import Receiver


def replay(path, seconds, mode):
    start = monotonic()
    report = json.loads((path / "result.json").read_text())
    if report["status"] != "terminated" or any(
        digest(path / name) != wanted for name, wanted in report["sha256"].items()
    ):
        raise ValueError("Incomplete or changed attempt")
    events = {name: tick for tick, name in report["result"]["events"]}
    cutoff = {"full": None, "no_before": "lift", "occluded": "release"}[mode]
    first = events[cutoff] if cutoff else report["ticks"] + 1
    last = events["release"] if mode == "no_before" else report["ticks"]
    moves = json.loads((path / "actions.json").read_text())
    with np.load(path / "packets.npz", allow_pickle=False) as archive:
        rows = {k: archive[k] for k in archive.files}
    images = rows.pop("depth_mm")
    times = rows.pop("images_s")
    driver = Driver()
    with np.load(path / "trial.npz", allow_pickle=False) as archive:
        commands = archive["actions"][:, 0]
    if len(commands) != report["ticks"] or len(moves) != len(commands) - CALIBRATION:
        raise ValueError("Wrong number of commands")
    for tick in range(len(commands) + 1):
        if monotonic() - start >= seconds:
            raise TimeoutError("Wall budget")
        packet = {k: v[tick] for k, v in rows.items()}
        image = np.searchsorted(times, packet["depth_time_s"])
        if times[image] != packet["depth_time_s"]:
            raise ValueError("Missing depth packet")
        packet["depth_mm"] = images[image]
        if first <= tick <= last:
            packet["depth_mm"] = np.zeros_like(packet["depth_mm"])
        if 0 < tick <= CALIBRATION:
            driver.command = commands[tick - 1]
        elif tick > CALIBRATION:
            action = moves[tick - CALIBRATION - 1]["action"]
            if not np.array_equal(driver.move(action), commands[tick - 1]):
                raise ValueError(f"Command disagreement at {tick}")
        driver.receive(packet)
        if tick == DESTINATION_TICK:
            empty = driver.calibrate()
        if tick == CALIBRATION:
            driver.begin(Patch(**report["patch"]), Receiver(**report["zone"]), empty)
        elif tick > CALIBRATION:
            driver.view = driver.memory.terrain()
            driver.update_evidence()
    result = driver.transfer.result(driver.blocked)
    if mode == "full":
        if json.loads(json.dumps(result)) != report["result"] or not np.array_equal(
            driver.observe(), np.load(path / "last.npy", allow_pickle=False)
        ):
            raise ValueError("Onboard replay changed")
    receipt = dict(
        mode=mode, start=first, end=last, receipt_sha256=digest(path / "result.json"),
        result=result, elapsed_s=monotonic() - start,
    )
    write(path / f"{mode}.json", receipt)
    print(result["reason"], receipt["elapsed_s"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--mode", choices=("full", "no_before", "occluded"), required=True)
    parser.add_argument("--seconds", type=int, required=True)
    replay(**vars(parser.parse_args()))
