"""Link meshes as triangles, and the boom cut by planes into convex pieces: each piece collides as
the convex hull of the mesh inside its region. Regions are lists of half-spaces (n, d) meaning
n . p <= d in the link frame."""

from __future__ import annotations

import itertools
from functools import cache
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).parent / "assets"
EPS = 1e-9
BIG = 10.0

LINK_MESH = {"base": "crawler", "upper": "body", "boom": "boom", "arm": "arm", "bucket": "bucket"}


def box(lo: tuple[float, float, float], hi: tuple[float, float, float]) -> list:
    out = []
    for k in range(3):
        n = np.zeros(3)
        n[k] = 1.0
        out += [(n, hi[k]), (-n, -lo[k])]
    return out


def _slabs(cuts: tuple[float, ...], names: tuple[str, ...], axis: int = 2) -> dict[str, list]:
    pieces = {}
    for name, (lo, hi) in zip(names, itertools.pairwise(cuts), strict=True):
        low, high = [-BIG] * 3, [BIG] * 3
        low[axis], high[axis] = lo, hi
        pieces[name] = box(tuple(low), tuple(high))
    return pieces


def _boom_pieces() -> dict[str, list]:
    return _slabs((-BIG, 0.25, 0.85, 1.4, 2.05, 3.1, 4.15, BIG),
                  ("foot", "lower", "knee", "bracket", "upper", "upper_far", "tip"))


PIECES = {"boom": _boom_pieces()}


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


def _inside(points: np.ndarray, region: list, tol: float = 1e-7) -> np.ndarray:
    keep = np.ones(len(points), bool)
    for n, d in region:
        keep &= points @ n <= d + tol
    return keep


def _region_edges(region: list) -> list[tuple[np.ndarray, np.ndarray]]:
    corners = []
    for (i, a), (j, b), (k, c) in itertools.combinations(enumerate(region), 3):
        m = np.array([a[0], b[0], c[0]])
        if abs(np.linalg.det(m)) < EPS:
            continue
        p = np.linalg.solve(m, [a[1], b[1], c[1]])
        if _inside(p[None], region)[0]:
            corners.append((p, {i, j, k}))
    edges = []
    for (p, s), (q, t) in itertools.combinations(corners, 2):
        if len(s & t) >= 2 and np.linalg.norm(p - q) > EPS:
            edges.append((p, q))
    return edges


def segment_hits(p: np.ndarray, q: np.ndarray, tri: np.ndarray) -> np.ndarray:
    d = q - p
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    h = np.cross(d, e2)
    a = np.einsum("ij,ij->i", e1, h)
    ok = np.abs(a) > EPS
    f = np.where(ok, 1.0 / np.where(ok, a, 1.0), 0.0)
    s = p - tri[:, 0]
    u = f * np.einsum("ij,ij->i", s, h)
    qv = np.cross(s, e1)
    v = f * (qv @ d)
    t = f * np.einsum("ij,ij->i", e2, qv)
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= 1)
    return p + t[hit, None] * d


def clipped_points(tri: np.ndarray, region: list) -> np.ndarray:
    verts = tri.reshape(-1, 3)
    points = [verts[_inside(verts, region)]]
    starts = tri.reshape(-1, 3)
    ends = np.roll(tri, -1, axis=1).reshape(-1, 3)
    for n, d in region:
        a, b = starts @ n - d, ends @ n - d
        cross = (a * b < 0)
        t = a[cross] / (a[cross] - b[cross])
        hit = starts[cross] + t[:, None] * (ends[cross] - starts[cross])
        points.append(hit[_inside(hit, region)])
    for p, q in _region_edges(region):
        points.append(segment_hits(p, q, tri))
    return np.unique(np.vstack(points).round(9), axis=0)


@cache
def link_pieces(link: str) -> dict[str, np.ndarray]:
    tri = link_triangles(link)
    out = {}
    for name, region in PIECES[link].items():
        points = clipped_points(tri, region) if region else np.unique(tri.reshape(-1, 3), axis=0)
        if len(points) < 4:
            raise ValueError(f"{link}/{name}: region holds no mesh")
        out[name] = points
    return out
