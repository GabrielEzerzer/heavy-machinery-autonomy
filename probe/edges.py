"""edges.py run SRC NAME | compare NAME..: one contact step for turned and tilted buckets at trench edges and on rough ground.

Every version gets the same soil, pose and motion. The first NAME to compare is the reference.
"""
import os, sys, tempfile
from pathlib import Path
import numpy as np
OUT = Path(os.environ.get("EDGES", tempfile.gettempdir())); CELLS = 0.1, 0.05, 0.025; COUNT = 60
def scenes(dx):
    rng = np.random.default_rng(11)
    n = round(6 / dx); axis = dx * (np.arange(n) - (n - 1) / 2); X, Y = np.meshgrid(axis, axis, indexing="ij")
    ground, pose, twist = np.zeros((COUNT, n, n), np.float32), np.zeros((COUNT, 2, 7), np.float32), np.zeros((COUNT, 2, 6), np.float32)
    for w in range(COUNT):
        way, at = rng.uniform(0, 2 * np.pi), rng.uniform(-0.45, 0.45)
        if w % 3 == 0: ground[w] = np.where(X * np.cos(way) + Y * np.sin(way) > at, 0, -0.4)
        elif w % 3 == 1: ground[w] = 0.35 * (X * np.cos(way) + Y * np.sin(way))
        else:
            for _ in range(6):
                a, b, c = rng.uniform(0, 2 * np.pi), rng.uniform(3, 9), rng.uniform(0, 6.3); ground[w] += 0.04 * np.sin(b * (X * np.cos(a) + Y * np.sin(a)) + c)
        yaw, pitch, roll = rng.uniform(0, 2 * np.pi), rng.uniform(-1.3, 1.3), rng.uniform(-0.35, 0.35)
        def q(angle, axis): return np.r_[np.sin(angle / 2) * np.eye(3)[axis], np.cos(angle / 2)]
        def times(a, b): return np.r_[a[3] * b[:3] + b[3] * a[:3] + np.cross(a[:3], b[:3]), a[3] * b[3] - a[:3] @ b[:3]]
        turn = times(q(yaw, 2), times(q(np.pi + pitch, 1), q(roll, 0)))
        pose[w, 1] = np.r_[rng.uniform(-0.3, 0.3, 2), 0, turn]; pose[w, 0, 6] = 1
        twist[w, 1] = np.r_[rng.uniform(-0.4, 0.4, 3), rng.uniform(-0.8, 0.8, 2), rng.uniform(-0.3, 0.3)]
        pose[w, 1, 2] = rng.uniform(-0.25, -0.05)
    return ground, pose, twist
def run(src, name):
    sys.path.insert(0, src + "/src")
    import warp as wp; wp.config.quiet = True
    from hma.world.articulation import articulated_model
    from hma.world.shell import Shell
    for dx in CELLS:
        model = articulated_model(tracks=True, soil_dx=dx); shell = Shell(model, COUNT, dx, 1 / 256, "cpu")
        whole = shell.steel if hasattr(shell, "steel") else shell.points; steel = np.unique((whole.points if hasattr(whole, "points") else whole).numpy(), axis=0)
        ground, pose, twist = scenes(dx)
        for w in range(COUNT):
            x, y, z, s = pose[w, 1, 3:]
            up = np.array([2 * (x * z - y * s), 2 * (y * z + x * s), 1 - 2 * (x * x + y * y)]); pose[w, 1, 2] -= (steel @ up).min()
        h, c = wp.array(ground, dtype=float, device="cpu"), wp.zeros(ground.shape, dtype=float, device="cpu")
        f = wp.zeros((COUNT, 2), dtype=wp.spatial_vector, device="cpu")
        shell.apply(h, c, wp.array(pose, dtype=wp.transform, device="cpu"), wp.array(twist, dtype=wp.spatial_vector, device="cpu"), f)
        np.savez_compressed(OUT / f"edges-{name}-{dx}.npz", wrench=f.numpy()[:, 1], moved=h.numpy() - ground)
    print(name, "ok")
def compare(names):
    kinds = "trench edge", "slope", "rough"
    for dx in CELLS:
        runs = [np.load(OUT / f"edges-{n}-{dx}.npz") for n in names]; ref = runs[0]; area = 1600 * dx * dx
        size = lambda a: np.linalg.norm(a, axis=1)
        for name, r in zip(names[1:], runs[1:]):
            for k, kind in enumerate(kinds):
                s = slice(k, None, 3); F, T = ref["wrench"][s, 3:], ref["wrench"][s, :3]; low = lambda a: -a["moved"][s].clip(None, 0).sum((1, 2)) * area
                f = size(r["wrench"][s, 3:] - F) / np.maximum(size(F), np.median(size(F))); t = size(r["wrench"][s, :3] - T) / np.maximum(size(T), np.median(size(T)))
                a, b = low(ref), low(r); m = np.abs(b - a) / np.maximum(a, np.median(a))
                print(f"{1000 * dx:5.0f} mm {kind:11} {name:9} force {100 * f.mean():5.1f}% worst {100 * f.max():5.1f}%  torque {100 * t.mean():5.1f}% worst {100 * t.max():5.1f}%  soil {100 * m.mean():5.1f}% worst {100 * m.max():5.1f}% total {100 * (b.sum() / a.sum() - 1):+5.1f}%  largest cell {1000 * np.abs(r['moved'][s] - ref['moved'][s]).max():5.2f} mm")
if __name__ == "__main__":
    run(*sys.argv[2:]) if sys.argv[1] == "run" else compare(sys.argv[2:])
