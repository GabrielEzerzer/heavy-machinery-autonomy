"""Check local penetration and the yield footprint at poses from an archived dig."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from hma.world import shell
from hma.world.dig import Dig
from hma.world.recording import provenance


def measure(world, probes):
    b = world.data.body("bucket")
    p = probes @ b.xmat.reshape(3, 3).T + b.xpos
    p = p[p[:, 2] < 0.1]
    h = world.ground
    cell = world._dx / 4
    xy = p[:, :2] / cell + (len(h) - 1) / 2
    ij = np.floor(xy).astype(int)
    a = xy - ij
    level = sum(
        h[ij[:, 0] + i, ij[:, 1] + j]
        * (1 - abs(a[:, 0] - i))
        * (1 - abs(a[:, 1] - j))
        for i in range(2)
        for j in range(2)
    )
    k = (level - p[:, 2]).argmax()
    centre = xy[k].round().astype(int)
    ix = np.where((abs(xy - centre) <= 2.5).all(axis=1))[0]
    cells = centre + np.mgrid[-5:6, -5:6].reshape(2, -1).T
    depth = h[tuple(cells.T)] - p[ix, 2, None]
    weights = (2.5 - abs(xy[ix, None] - cells)).clip(0, 1).prod(axis=2)
    mean = (depth.clip(min=0) * weights).sum(axis=1) / 16
    return dict(
        frame=world.index,
        cell=centre.tolist(),
        depth_mm=(level[k] - p[k, 2]) * 1000,
        ground_mm=float(h[tuple(centre)]) * 1000.0,
        point_mm=p[k, 2] * 1000,
        mean_mm=mean[ix == k].item() * 1000,
        highest_mean_mm=mean.max() * 1000,
        over=int((mean > 0.025).sum()),
        probes=len(ix),
    )


def main(source, first, last):
    w = Dig(replay=source, device="cpu")
    assert w._dx == 0.05 and w.hz == 256
    points = shell._panels(*shell._samples(w.model, 0.00625), 0.00625)[-1]
    probes = points[points[:, :, 3] > 0, :3]
    results = []
    w.step(first)
    for frame in range(first, last + 1):
        if w.index < frame:
            w.step()
        results.append(measure(w, probes))
    return dict(
        provenance("cpu"),
        archive_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        source=np.load(source)["revision"].item(),
        dx=w._dx,
        hz=w.hz,
        dirty=subprocess.check_output(["git", "status", "--porcelain"], text=True),
        results=results,
    )


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])), indent=2))
