"""fixed.py [CELL_MM..] [--soil NAME]: fixed bucket paths against the original contact on 12.5 mm cells at 1,024 Hz.

Counts checks over the limits for the original, the first panels and this checkout, and names what is new.
"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
here = Path(__file__).parent; sys.path.insert(0, os.environ["HMA_TREE"] + "/src")
def one(job):
    from hma.world import paths
    path, place, mm, soil = job
    rows = paths._measure((path, place, soil, (mm / 1000, 256), "cpu"))[0]
    return f"{path}-{place}-{mm}-256-{soil}", rows
def errors(rows, fine, limits):
    out = {}
    for k in limits:
        most = max(abs(r[k]) for r in fine) / 4
        for i, (r, f) in enumerate(zip(rows, fine, strict=True)):
            out[i, f["stage"], k] = (r[k] - f[k]) / max(abs(f[k]), most)
    return out
if __name__ == "__main__":
    from hma.world.paths import LIMITS
    args = sys.argv[1:]; soils = ["sand", "clay", "gravel"]
    if "--soil" in args:
        i = args.index("--soil"); soils = [args[i + 1]]; args = args[:i] + args[i + 2:]
    cells = [float(a) for a in args] or [100.0, 50.0, 25.0]
    known = json.loads((here / "references.json").read_text())["paths"]
    jobs = [(p, q, c, s) for s in soils for c in cells for p in ("load", "push", "loosen") for q in ("aligned", "turned")]
    with ProcessPoolExecutor(int(os.environ.get("JOBS", 3))) as pool:
        mine = dict(pool.map(one, jobs))
    for s in soils:
        for c in cells:
            over = {}; mean = {}
            for label, rows in {**known, "this": mine}.items():
                over[label] = set(); every = {k: [] for k in LIMITS}
                for name in (n for n in mine if n.endswith(f"-{c}-256-{s}")):
                    fine = known["original"][name.replace(f"-{c}-256-", "-12.5-1024-")]
                    for (i, stage, k), v in errors(rows[name], fine, LIMITS).items():
                        every[k].append(abs(v))
                        if abs(v) > LIMITS[k]:
                            over[label].add((name, i, stage, k, round(100 * v)))
                mean[label] = " ".join(f"{k} {100 * sum(v) / len(v):.1f}" for k, v in every.items())
            was = {x[:4] for x in over["original"]}
            print(s, c, "mm, over the limit:", {k: len(v) for k, v in over.items()})
            for label in mean: print(f"   {label:9} mean error % {mean[label]}")
            for x in sorted(over["this"]):
                if x[:4] not in was: print("   NEW", *x)
    for s in ("clay", "gravel"):
        n = f"push-aligned-50.0-256-{s}"
        if n in mine:
            get = lambda rows: round(next(r["raised_kg"] for r in rows if r["stage"] == "carry"), 1)
            print("raised in carry, kg", s, {"reference": get(known["original"][f"push-aligned-12.5-1024-{s}"]), **{k: get(r[n]) for k, r in {**known, "this": mine}.items()}})
