"""Deepest overlap of an intact wall with the back and cheeks, as in the wall test, for many starts."""
import sys, os
import numpy as np
S = sys.argv[1]; sys.path.insert(0, S + "/src"); sys.path.insert(0, S + "/tests")
import warp as wp; wp.config.quiet = True
from test_world_shell import Bed
from hma.world.balance import _triangles
from hma.world.articulation import articulated_model
for dx in (0.1, 0.05):
    model = articulated_model(tracks=True, soil_dx=dx); bed = Bed((model, dx), 3 * 8)
    h = bed.h.numpy(); x = dx * (np.arange(h.shape[1]) - (h.shape[1] - 1) / 2)
    for q in range(8):
        s = 3 * q
        h[s, x < 0, :] = -0.18; h[s + 1][:, x < 0.5] = -0.18; h[s + 2][:, x > -0.5] = -0.18
    pose = bed.pose.numpy()[:, 1]; pose[:, 2] = 0.65
    velocity = bed.v.numpy()[:, 1, 3:5]; velocity[:] = np.tile([[1, 0], [0, 1], [0, -1]], (8, 1))
    pose[:, :2] -= velocity * np.repeat(np.arange(8) / 8 * dx, 3)[:, None]
    steel = np.unique(np.vstack([_triangles(model, model.geom(n)) for n in ("bucket_shell", "bucket_cheek_1", "bucket_cheek_2")]).reshape(-1, 3), axis=0)[:, [2, 1, 0]] * [-1, 1, 1]
    most = np.zeros(len(h))
    for _ in range(round(0.5 / bed.shell.dt)):
        bed.apply(); pose[:, :2] += velocity * bed.shell.dt
        p = pose[:, None, :3] + steel; index = p[:, :, :2] / dx + 0.5 * (h.shape[1] - 1); i, j = index.astype(int).transpose(2, 0, 1); a, b = (index % 1).transpose(2, 0, 1); w = np.arange(len(h))[:, None]
        left = (1 - b) * h[w, i, j] + b * h[w, i, j + 1]; right = (1 - b) * h[w, i + 1, j] + b * h[w, i + 1, j + 1]
        most = np.maximum(most, ((1 - a) * left + a * right - p[:, :, 2]).max(axis=1))
    print(sys.argv[2], dx, "mm back / cheek / cheek:", (1000 * most.reshape(8, 3)).round(1).T.tolist(), flush=True)
