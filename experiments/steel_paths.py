"""Follow the written sand paths and keep complete results, to judge a change against a
stored fine reference.

    python experiments/steel_paths.py OUT CELL_MM:HZ[,CELL_MM:HZ...]
        [--jobs N] [--device D] [--reference DIR] [--material M]
        [--only PATH-PLACE[,..]]

Each case is pickled with its revision. With --reference the cases are compared as
hma.world.paths compares them.
"""

import argparse
import hashlib
import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from hma.world import paths
from hma.world.recording import provenance


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("settings")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--material", default="sand")
    parser.add_argument("--only", help="paths and places to follow, such as loosen-turned")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    settings = [s.split(":") for s in args.settings.split(",")]
    settings = [(float(cell) / 1000, int(hz)) for cell, hz in settings]
    cases = [
        (source, place, args.material, setting, args.device)
        for setting, source, place in product(settings, paths.PATHS, paths.PLACES)
        if not args.only or f"{source}-{place}" in args.only.split(",")
    ]
    identity = provenance(args.device)
    command = {key: str(value) for key, value in vars(args).items()}
    files, compared, failures = {}, [], []
    with ProcessPoolExecutor(args.jobs) as pool:
        for case, got in zip(cases, pool.map(paths._measure, cases), strict=True):
            source, place, material, (dx, hz), _ = case
            name = f"{source}-{place}-{material}-{dx * 1000:g}-{hz}.pickle"
            (args.out / name).write_bytes(pickle.dumps(got))
            files[name] = hashlib.sha256((args.out / name).read_bytes()).hexdigest()
            if args.reference:
                fine = args.reference / f"{source}-{place}-{material}-12.5-1024.pickle"
                files[f"reference {fine.name}"] = hashlib.sha256(fine.read_bytes()).hexdigest()
                result, flags = paths.compare(got, pickle.loads(fine.read_bytes()))
                at = dict(path=source, place=place, cell_mm=dx * 1000, hz=hz)
                compared.append(at | result)
                failures += [f"{source} {place} at {dx * 1000:g} mm, {hz} Hz: {f}" for f in flags]
            print(name, flush=True)
    report = dict(identity, command=command, cases=compared, failures=failures, files=files)
    out = args.out / "report.json"
    out.write_text(json.dumps(report, indent=1, default=str))
    print(len(failures), hashlib.sha256(out.read_bytes()).hexdigest())
    print("\n".join(failures))


if __name__ == "__main__":
    main()
