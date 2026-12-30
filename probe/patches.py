"""patches.py [CELL_MM..] [--quick]: soil patches against the original contact on 12.5 mm cells.

Prints the mean and worst error of the original, the first panels and this checkout.
"""
import contextlib, io, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
here = Path(__file__).parent; sys.path.insert(0, os.environ["HMA_TREE"] + "/src")
KEYS = "work_j", "moved_kg", "peak_force_n", "rise_j"
CASES = dict(flat=((0, 0), 0), wall=((0, 0), 0), translated=((0.017, -0.009), 0), rotated=((0.017, -0.009), 30), diagonal=((0.006, 0.018), 45))
def one(job):
    name, mm = job
    import warp as wp; wp.config.quiet = True
    from hma.world.articulation import articulated_model
    from hma.world.refinement import sweep
    with contextlib.redirect_stdout(io.StringIO()):
        model = articulated_model(tracks=True, soil_dx=0.025)
        offset, yaw = CASES[name]
        return [{"case": name, **r} for r in sweep(model, mm / 1000, trench=name != "flat", offset=offset, yaw=yaw)]
if __name__ == "__main__":
    quick = "--quick" in sys.argv
    cells = [float(a) for a in sys.argv[1:] if a != "--quick"] or [25.0, 50.0, 100.0]
    names = ["flat", "wall", "translated"] if quick else list(CASES)
    known = json.loads((here / "references.json").read_text())["patches"]
    index = lambda rows: {(r["case"], r["pass"], r["cell_mm"]): r for r in rows}
    jobs = [(n, c) for c in cells for n in names]
    with ProcessPoolExecutor(int(os.environ.get("JOBS", 3))) as pool:
        mine = index(r for rows in pool.map(one, jobs) for r in rows)
    sets = {"original": index(known["original"]), "panels": index(known["panels"]), "this": mine}
    for c in cells:
        for k in KEYS:
            line = f"{c:6} {k:13}"
            for label, rows in sets.items():
                e = [100 * (rows[q][k] / sets["original"][q[0], q[1], 12.5][k] - 1) for q in mine if q[2] == c]
                line += f" | {label} mean abs {sum(map(abs, e)) / len(e):5.1f} bias {sum(e) / len(e):+5.1f} worst {max(e, key=abs):+6.1f}"
            print(line, flush=True)
