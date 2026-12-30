"""Visual-only soil heightfield on a 20 m square, with heights in metres indexed [ix, iy].
Cell centres sit at (i + 0.5 - n / 2) * dx. A level skirt hides the edge. No geom collides.
"""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from numba import njit

EXTENT = 20.0
CELL_SIZES = (0.1, 0.05, 0.025)
LOW, HIGH = -2.0, 2.0
_GRID, _SKIRT = 1.0, 60.0
_GROUND = np.array([0.6, 0.5, 0.37])
_CUT = np.array([0.33, 0.23, 0.15])
_FILL = np.array([0.49, 0.35, 0.22])


def _section(root, name):
    child = root.find(name)
    return ET.SubElement(root, name) if child is None else child


def add_surface(root: ET.Element, dx: float = 0.1) -> None:
    if dx not in CELL_SIZES:
        raise ValueError("Expected a cell size of 0.1, 0.05 or 0.025 m")
    n = round(EXTENT / dx)
    radius = (n - 1) * dx / 2
    asset = _section(root, "asset")
    ET.SubElement(
        asset,
        "hfield",
        name="soil",
        nrow=str(n),
        ncol=str(n),
        size=f"{radius} {radius} {HIGH - LOW} .05",
    )
    ET.SubElement(
        asset,
        "texture",
        name="soil",
        type="2d",
        builtin="flat",
        width=str(n),
        height=str(n),
        rgb1=" ".join(map(str, _GROUND)),
    )
    ET.SubElement(asset, "material", name="soil", texture="soil", specular="0", shininess="0")
    visual = dict(contype="0", conaffinity="0", mass="0", group="2")
    world = _section(root, "worldbody")
    ET.SubElement(
        world,
        "geom",
        name="soil",
        type="hfield",
        hfield="soil",
        pos=f"0 0 {LOW}",
        material="soil",
        **visual,
    )
    half, depth = (_SKIRT - radius) / 2, -LOW / 2
    for sign in (1, -1):
        for x, y, sx, sy in ((radius + half, 0, half, radius), (0, radius + half, _SKIRT, half)):
            ET.SubElement(
                world,
                "geom",
                type="box",
                pos=f"{sign * x} {sign * y} {-depth}",
                size=f"{sx} {sy} {depth}",
                rgba=" ".join(map(str, _GROUND)) + " 1",
                **visual,
            )


def _span(model):
    i = model.hfield("soil").id
    n = model.hfield_nrow[i]
    if model.hfield_ncol[i] != n:
        raise ValueError("Expected a square soil heightfield")
    start = model.hfield_adr[i]
    return i, n, slice(start, start + n * n)


@njit(cache=True, nogil=True, fastmath={"nnan", "nsz"})
def _highest(row):
    top = row[0]
    for h in row:
        top = max(top, h)
    return top


@njit(cache=True, nogil=True)
def _store(height, out):
    """Write heights above the bed floor over their range, swapping axes. Zero if not finite."""
    n = len(height)
    top, finite = HIGH, True
    for i in range(n):
        for h in height[i]:
            finite &= h - h == 0
        top = max(top, _highest(height[i]))
    if not finite:
        return 0.0
    size, row = top - LOW, np.empty(n, np.float32)
    for i in range(n):
        for j in range(n):
            row[j] = (max(np.float64(height[i, j]), LOW) - LOW) / size
        for j in range(n):
            out[j * n + i] = row[j]
    return size


def update_surface(model: mj.MjModel, height) -> None:
    """Keep the bed floor fixed and expand the rendering range for tall spoil piles."""
    i, n, span = _span(model)
    height = np.asarray(height)
    height = np.ascontiguousarray(height, None if height.dtype == np.float32 else float)
    size = _store(height, model.hfield_data[span]) if height.shape == (n, n) else 0
    if not size:
        raise ValueError(f"Expected finite heights in metres shaped ({n}, {n})")
    model.hfield_size[i, 2] = size


def heights(model: mj.MjModel) -> np.ndarray:
    i, n, span = _span(model)
    return model.hfield_data[span].reshape(n, n).T * model.hfield_size[i, 2] + LOW


def paint(model: mj.MjModel, baseline) -> None:
    """Colour cut and filled cells against a baseline, over a faint one metre grid."""
    i, n, _ = _span(model)
    change = heights(model) - baseline
    cut = np.clip((-change - 0.005) / 0.06, 0, 1)[..., None]
    fill = np.clip((change - 0.005) / 0.05, 0, 1)[..., None]
    colour = _GROUND * (1 - cut - fill) + _CUT * cut + _FILL * fill
    dx = EXTENT / n
    centre = (np.arange(n) + 0.5 - n / 2) * dx
    near = np.abs(centre - _GRID * np.round(centre / _GRID)) < dx / 2
    colour[near[:, None] | near[None, :]] *= 0.96
    texture = model.mat_texid[model.mat("soil").id, mj.mjtTextureRole.mjTEXROLE_RGB]
    start = model.tex_adr[texture]
    rgb = np.round(255 * colour.transpose(1, 0, 2)[::-1]).astype(np.uint8)
    model.tex_data[start : start + rgb.size] = rgb.ravel()
