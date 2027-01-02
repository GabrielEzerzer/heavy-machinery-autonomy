"""Follow the written sand paths and keep complete results, so a change can be judged against a stored fine reference.

    python experiments/steel_paths.py OUT CELL_MM:HZ[,CELL_MM:HZ...] [--jobs N] [--device D] [--reference DIR] [--material M]

Each case is pickled with its revision. With --reference the cases are compared as hma.world.paths compares them.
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
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    settings = [(float(a) / 1000, int(b)) for a, b in (s.split(":") for s in args.settings.split(","))]
    cases = [(p, q, args.material, s, args.device) for s, p, q in product(settings, paths.PATHS, paths.PLACES)]
    identity = provenance(args.device)
    report = dict(identity, command=vars(args) | {"out": str(args.out), "reference": str(args.reference)}, cases=[], failures=[], files={})
    with ProcessPoolExecutor(args.jobs) as pool:
        for case, got in zip(cases, pool.map(paths._measure, cases)):
            source, place, material, (dx, hz), _ = case
            name = f"{source}-{place}-{material}-{dx * 1000:g}-{hz}.pickle"
            (args.out / name).write_bytes(pickle.dumps(got))
            report["files"][name] = hashlib.sha256((args.out / name).read_bytes()).hexdigest()
            if args.reference:
                fine = args.reference / f"{source}-{place}-{material}-12.5-1024.pickle"
                report["files"]["reference " + fine.name] = hashlib.sha256(fine.read_bytes()).hexdigest()
                result, flags = paths.compare(got, pickle.loads(fine.read_bytes()))
                report["cases"].append(dict(path=source, place=place, cell_mm=dx * 1000, hz=hz, **result))
                report["failures"] += [f"{source} {place} at {dx * 1000:g} mm, {hz} Hz: {f}" for f in flags]
            print(name, flush=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=1, default=str))
    print(len(report["failures"]), hashlib.sha256((args.out / "report.json").read_bytes()).hexdigest())
    print("\n".join(report["failures"]))


if __name__ == "__main__":
    main()
