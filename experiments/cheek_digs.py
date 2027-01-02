"""Replay both digs that raised a contact flag and save their independent checks."""

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

from hma.world import qualify, verify
from hma.world.dig import Dig
from hma.world.recording import provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--dx", type=float, default=0.05)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--case", choices=["script", "interrupt"], default="script")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    tag = args.case + ("-pilot" if args.pilot else "")
    target = args.out / (tag + ".npz")
    receipt = target.with_suffix(".json")
    dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True)
    if dirty or receipt.exists() or target.exists():
        raise ValueError("Use a fresh destination and a clean checkout")
    start = time.perf_counter()
    result = dict(provenance("cpu"), edits=dirty, dx=args.dx, hz=256, case=args.case)
    try:
        if args.case == "script":
            w = Dig(device="cpu", dx=args.dx, hz=256)
            if args.pilot:
                for _ in range(365):
                    w._advance(1)
                result.update(frames=w.index, peak=w.terrain.screen.peak.numpy().tolist())
            else:
                w.record(target)
                result["report"] = verify.verify(target)
        else:
            assert not args.pilot
            result["seed"] = 83
            result["report"] = qualify._trial(target, "cpu", args.dx, 83)
    except Exception as e:
        result["error"] = repr(e)
        raise
    finally:
        if target.exists():
            result["sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
        result["seconds"] = time.perf_counter() - start
        receipt.write_text(json.dumps(result, default=str, indent=2))
        report = result.pop("report", {})
        print(result, report.get("failures"), report.get("inspect_wall"), report.get("monitor"))


if __name__ == "__main__":
    main()
