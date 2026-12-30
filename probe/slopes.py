"""slopes.py run TREE SHA | compare OLD NEW..: how slopes answer to bucket steel, step after step, on one revision and between them.

Single updates put the bucket at random turns on rough ground. Passes carry one sloping bed through neighbouring poses,
with every step's clock, moving window and ceiling reset: a push through a bank, a dip that lifts clear and comes back, and a turn on the spot.
Each revision uses its own steel and bounds as Terrain does. No bucket contact runs, so only the slopes can differ.
"""
import hashlib, os, subprocess, sys
from pathlib import Path
import numpy as np
OUT = Path(os.environ["SLOPES"]); KEYS = "ceiling", "has", "dirty", "clock", "height", "compaction"
def quat(rng, k): return rng.normal(size=4) if k % 3 else np.array([rng.normal() * .1, -np.sin(a := rng.uniform(0, 1.5)), rng.normal() * .1, np.cos(a)])
def unit(q): return np.asarray(q) / np.linalg.norm(q)
def passes(dt):
    t = np.arange(256) * dt; pitch = lambda a: np.stack([0 * a, -np.sin(a / 2), 0 * a, np.cos(a / 2)], 1)
    push = np.c_[-.6 + 1.2 * t, .13 + .05 * t, .62 - .1 * t, pitch(1.45 + .3 * t)]
    dip = np.c_[.4 - .3 * t, -.31 + .2 * t, .55 + .9 * np.sin(2 * np.pi * t) ** 2, pitch(1.2 + .5 * np.sin(2 * np.pi * t))]
    s = np.stack([0 * t, 0 * t, np.sin(.4 * t), np.cos(.4 * t)], 1); base = np.array([.05, -.72, .04, .69])
    turn = np.c_[0 * t + .2, 0 * t + .1, 0 * t + .5, np.array([[a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]] for a, b in ((x, base) for x in s)])]
    for p in (push, dip, turn): p[:, 3:] /= np.linalg.norm(p[:, 3:], axis=1)[:, None]; yield p
def run(tree, sha):
    here = Path(__file__).resolve().parents[1]; g = lambda *a: subprocess.check_output(["git", "-C", str(here), *a], text=True).strip()
    assert not g("status", "--porcelain"), "probe has changes"; print("probe", g("rev-parse", "HEAD"))
    import warp as wp
    from hma.world.articulation import articulated_model
    from hma.world.avalanche import Avalanche
    from hma.world.shell import Shell
    model = articulated_model(tracks=True, soil_dx=.1); out = {}; rng = np.random.default_rng(11); dt = 1 / 256
    for dx in (.1, .05, .025):
        shell = Shell(model, 1, dx, dt, "cpu"); steel = getattr(shell, "steel", shell.points); points = getattr(steel, "points", steel).numpy(); n = round(20 / dx)
        slopes = Avalanche(1, dx, dt, "cpu", bounds=(wp.vec3(*points.min(axis=0)), wp.vec3(*points.max(axis=0)))); x = (np.arange(n) - (n - 1) / 2) * dx
        def rough(a, b): return .25 * np.sin(a * x)[:, None] * np.cos(b * x)[None] + rng.normal(0, .01, (n, n))
        def now(h, c): return [a.numpy().copy() for a in (slopes.ceiling, slopes._slope.has_ceiling, slopes._dirty_ceiling, slopes.clock, h, c)]
        def step(h, c, pose): slopes.apply(h, c, wp.array(np.array([[[0, 0, 9, 0, 0, 0, 1], pose]], np.float32), dtype=wp.transform, device="cpu"), steel)
        def bed(a, k): return wp.array(a[None].astype(np.float32), dtype=float, device="cpu"), wp.array((k * np.abs(np.sin(3 * x))[None, None] * np.ones((1, n, 1))).astype(np.float32), dtype=float, device="cpu")
        rows, held = [], 0
        for k in range(60):
            h, c = bed(rough(rng.uniform(1, 4), rng.uniform(1, 4)), .02 * (k % 2)); xy = rng.uniform(-3, 3, 2) if k % 7 else rng.uniform(9, 10, 2)
            pose = np.r_[xy, rng.uniform(-.6, 1.6), unit(quat(rng, k))]; slopes.clock.fill_(slopes.period - 1); step(h, c, pose); rows.append(now(h, c)); held += int(rows[-1][1][0])
        for i, key in enumerate(KEYS): out[f"single {dx} {key}"] = np.array([hashlib.sha256(r[i].tobytes()).hexdigest() for r in rows])
        slopes.reset()
        for name, path in zip(("push", "dip", "turn"), passes(dt)):
            ground = np.clip(.5 * x[:, None] + .1 * np.sin(2 * x)[None], -.3, .35) + rng.normal(0, .005, (n, n)); h, c = bed(ground, .02); first = h.numpy().copy(); rows, on, ups = [], 0, 0
            for k, pose in enumerate(path):
                if k == 150: slopes.reset(np.array([True]))
                step(h, c, pose); rows.append(now(h, c)); up = rows[-1][3][0] == 0; ups += up; on += up and rows[-1][1][0]
            for i, key in enumerate(KEYS): out[f"{name} {dx} {key}"] = np.array([hashlib.sha256(r[i].tobytes()).hexdigest() for r in rows])
            out[f"{name} {dx} end"] = h.numpy()[0]; print(f"{dx * 1000:4.0f} mm {name:5s} {len(path)} steps, {ups} slope updates, {on} with steel in soil, {int((h.numpy() != first).sum())} columns moved")
        print(f"{dx * 1000:4.0f} mm single updates 60, {held} with steel in soil, {len(points)} points")
    np.savez(OUT / f"slopes-{sha}.npz", **out)
def compare(old, *new):
    a = np.load(OUT / f"slopes-{old}.npz"); bad = 0
    for sha in new:
        b = np.load(OUT / f"slopes-{sha}.npz"); assert a.files == b.files; total = differ = 0; worst = 0.
        for k in a.files:
            if k.endswith(" end"): worst = max(worst, float(np.abs(a[k] - b[k]).max()))
            else:
                wrong = a[k] != b[k]; total += len(wrong); differ += int(wrong.sum())
                if wrong.any() and not k.endswith(("has", "dirty")): print(f"  {sha} {k}: {int(wrong.sum())} of {len(wrong)}, first at {int(wrong.argmax())}")
        print(f"{old} against {sha}: {differ} of {total} arrays differ, largest height difference after a pass {1000 * worst:.3f} mm"); bad |= differ > 0
    return bad
if __name__ == "__main__": sys.exit(run(*sys.argv[2:]) if sys.argv[1] == "run" else compare(*sys.argv[2:]))
