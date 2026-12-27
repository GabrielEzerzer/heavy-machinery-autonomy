"""Link meshes as triangles, and the boom sliced across its length into pieces.

Each piece collides as the convex hull of the mesh between two cuts.
"""

from __future__ import annotations

from functools import cache
from itertools import pairwise
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).parent / "assets"
LINK_MESH = {"base": "crawler", "upper": "body", "boom": "boom", "arm": "arm", "bucket": "bucket"}
BOOM_CUTS = (-10.0, 0.25, 0.85, 1.4, 2.05, 3.1, 4.15, 10.0)
BOOM_PIECES = ("foot", "lower", "knee", "bracket", "upper", "upper_far", "tip")


@cache
def link_triangles(link: str) -> np.ndarray:
    verts, faces = [], []
    for line in (ASSETS / f"{LINK_MESH[link]}.obj").read_text(encoding="ascii").splitlines():
        kind, *fields = line.split() or [""]
        if kind == "v":
            verts.append([float(x) for x in fields[:3]])
        elif kind == "f":
            corners = [int(f.split("/")[0]) - 1 for f in fields]
            faces += [(corners[0], a, b) for a, b in zip(corners[1:], corners[2:], strict=False)]
    return np.array(verts)[np.array(faces)]


@cache
def boom_pieces() -> dict[str, np.ndarray]:
    triangles = link_triangles("boom")
    starts, ends = triangles.reshape(-1, 3), np.roll(triangles, -1, axis=1).reshape(-1, 3)
    pieces = {}
    for name, (low, high) in zip(BOOM_PIECES, pairwise(BOOM_CUTS), strict=True):
        points = [starts]
        for z in (high, low):
            a, b = starts[:, 2] - z, ends[:, 2] - z
            crosses = a * b < 0
            t = a[crosses] / (a[crosses] - b[crosses])
            points.append(starts[crosses] + t[:, None] * (ends[crosses] - starts[crosses]))
        points = np.vstack(points)
        inside = (points[:, 2] >= low - 1e-7) & (points[:, 2] <= high + 1e-7)
        pieces[name] = np.unique(points[inside].round(9), axis=0)
    return pieces
