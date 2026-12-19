"""ZX120 visual foundation, dimensioned from KA-EN200ID pp. 4–6.
The PWRI meshes in machine/assets (see NOTICE) are split, refitted and recoloured in memory.
"""

import xml.etree.ElementTree as ET
from functools import partial
from io import BytesIO

import numpy as np

from hma.machine.collision import link_triangles
from hma.machine.mass import GAUGE, SHOE_WIDTH, TRACK_HEIGHT, TUMBLER

_SIDES = (("left", 1), ("right", -1))
_ROLLER_X = np.linspace(-1.08, 1.08, 7)


def _parts(link):
    """Index welded components by their first triangle in the unlabelled V1 OBJ."""
    triangles = link_triangles(link)
    points, faces = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    faces = faces.reshape(-1, 3)
    labels = np.arange(len(points))
    while True:
        old = labels.copy()
        np.minimum.at(labels, faces, labels[faces].min(axis=1, keepdims=True))
        labels = labels[labels]
        if np.array_equal(old, labels):
            break
    groups = labels[faces[:, 0]]
    return {i: triangles[groups == groups[i]] for i in np.unique(groups, return_index=True)[1]}


def _fit(a, low, high):
    low = np.asarray(low)
    return low + (a - a.min(axis=(0, 1))) * ((high - low) / np.ptp(a, axis=(0, 1)))


def _section(belt):
    x, _, z = belt.transpose(2, 0, 1)
    return belt[((x > -0.13) & (x < 0.02) & (z < 0.125)).all(axis=1)]


def _shoe(belt):
    """Close the cut ends of a flat triple-grouser section from the bottom run."""
    shoe = _section(belt)
    x, y, z = shoe.transpose(2, 0, 1)
    y[:] = _fit(y, -SHOE_WIDTH / 2, SHOE_WIDTH / 2)
    z[:] = z.round(3)
    x[:] = _fit(x, -0.070, 0.070)
    ends = []
    for sign in (-1, 1):
        edge = (sign * x > 0.069) & (z > 0.02)
        x[edge] = sign * 0.087
        corners = np.unique(shoe[edge], axis=0)
        corners = corners[np.lexsort((corners[:, 2], corners[:, 1]))]
        ends.append(corners[[[0, 2, 3], [0, 3, 1]]][:, ::sign])
    return np.concatenate([shoe, *ends])


def _loop(section):
    """Six shoes at each end and sixteen per run. The carrier lifts the upper run."""
    x, y, z = section.transpose(2, 0, 1)
    run = np.linspace(-TUMBLER, TUMBLER, 17)
    top = np.interp(np.abs(run), [0.18, TUMBLER], [TRACK_HEIGHT, 0.7])
    for start, height, slope in zip(run[:-1], top[:-1], np.diff(top), strict=True):
        yield np.stack([start + 0.09 + x, y, z], axis=2)
        yield np.stack([start + 0.09 - x, y, height + slope * (0.5 - x / 0.18) - z], axis=2)
    for sign in (-1, 1):
        for angle in np.deg2rad(np.arange(-75, 90, 30)):
            radius = 0.35 - z
            theta = angle + x / 0.18 * np.pi / 6
            yield np.stack(
                [
                    sign * (TUMBLER + radius * np.cos(theta)),
                    sign * y,
                    0.35 + radius * np.sin(theta),
                ],
                axis=2,
            )


def _track(parts):
    shoes = np.concatenate(list(_loop(_shoe(parts[0]))))
    shoes[:, :, 0] = _fit(shoes[:, :, 0], -1.79, 1.79)
    yield "shoes", "track", shoes
    link = _fit(_section(parts[3120]), (-0.09, -0.08, 0.042), (0.09, 0.08, 0.10))
    yield "chain", "dark", np.concatenate(list(_loop(link)))
    frame = np.concatenate([parts[i] for i in (3894, 3921)])
    yield "frame", "dark", _fit(frame, (-1.61, -0.30, 0.142), (1.18, 0.19, 0.649))
    bolts = np.concatenate([p for i, p in parts.items() if 4225 <= i < 4337])
    drive = np.concatenate([parts[4063], bolts])
    drive = _fit(drive, (-0.25, -0.1, 0.1), (0.25, 0.24, 0.6)) - [TUMBLER, 0, 0]
    yield "sprocket", "dark", drive[: -len(bolts)]
    yield "drive_bolts", "track", drive[-len(bolts) :]
    idler = _fit(parts[4145], (-0.25, -0.12, 0.1), (0.25, 0.12, 0.6))
    yield "idler", "track", idler + [TUMBLER, 0, 0]
    yield "idler_guide", "dark", _fit(parts[3908], (1.12, 0.12, 0.25), (1.51, 0.17, 0.45))
    yield "carrier", "track", _fit(parts[4045], (-0.067, -0.08, 0.556), (0.067, 0.08, 0.69))
    roller = _fit(parts[4035], (-0.081, -0.20, 0.10), (0.081, 0.20, 0.262))
    for i, x in enumerate(_ROLLER_X):
        yield f"roller_{i}", "track", roller + [x, 0, 0]


def _crawler(base, mesh):
    parts = _parts("base")
    chassis = parts[5554]
    chassis[:, :, 2] += 0.44 - chassis[np.abs(chassis[:, :, 1]) < 0.5, 2].min()
    mesh("chassis", "dark", chassis)
    for name, material, radius, bottom, top in (
        ("pedestal", "dark", 0.48, 0.635, 0.805),
        ("slew_bearing", "steel", 0.54, 0.805, 0.87),
        ("slew_seal", "track", 0.525, 0.87, 0.89),
    ):
        ET.SubElement(
            base,
            "geom",
            name=name,
            type="cylinder",
            material=material,
            pos=f"0 0 {(bottom + top) / 2}",
            size=f"{radius} {(top - bottom) / 2}",
        )
    for name, material, triangles in _track(parts):
        for side, sign in _SIDES:
            points = triangles[:, ::sign] * [1, sign, 1] + [0, sign * GAUGE / 2, 0]
            mesh(f"{side}_{name}", material, points)
    for side, sign in _SIDES:
        ET.SubElement(
            base,
            "geom",
            name=f"{side}_idler_axle",
            type="cylinder",
            material="dark",
            pos=f"{TUMBLER} {sign * GAUGE / 2} 0.35",
            size="0.083 0.19",
            zaxis="0 1 0",
        )
        for i, x in enumerate(_ROLLER_X):
            ET.SubElement(
                base,
                "geom",
                name=f"{side}_hub_{i}",
                type="cylinder",
                material="dark",
                pos=f"{x} {sign * 1.20} 0.181",
                size="0.044 0.012",
                zaxis="0 1 0",
            )


def _tail(triangles):
    """Subdivide broad rear faces before bending them about the swing axis."""
    pieces = []
    while len(triangles):
        wide = np.ptp(triangles[:, :, 1], axis=1) > 0.16
        pieces.append(triangles[~wide])
        t = triangles[wide]
        y = t[:, :, 1]
        edge = np.abs(y - np.roll(y, -1, axis=1)).argmax(axis=1)
        order = (edge[:, None] + np.arange(3)) % 3
        a, b, c = t[np.arange(len(t))[:, None], order].transpose(1, 0, 2)
        mid = (a + b) / 2
        triangles = np.vstack([np.stack((a, mid, c), axis=1), np.stack((mid, b, c), axis=1)])
    tail = np.concatenate(pieces)
    x, y, _ = tail.transpose(2, 0, 1)
    seam = x.max()
    x[:] = seam + (x - seam) * (np.sqrt(2.13**2 - y**2) + seam) / (seam - x.min())
    return tail


def _house(upper, mesh):
    parts = _parts("upper")
    shell = parts[816]
    x, y, z = shell.transpose(2, 0, 1)
    y[:] = np.interp(y, [y.min(), -0.6, 0.22, y.max()], [-1.23, -0.6, 0.22, 1.23])
    y[x < -0.77] *= 1.227 / 1.23
    z[:] = np.interp(z, [z.min(), 0, 1, z.max()], [-0.11, 0, 1, 1.74])
    windows = slice(2285, 2505)
    mesh("cab_glass", "glass", shell[windows])
    shell = np.delete(shell, windows, axis=0)
    rear = shell[:, :, 0].min(axis=1) < -1.68
    mesh("counterweight", "paint", _tail(shell[rear]))
    shell = shell[~rear]
    cab = (shell[:, :, 0].min(axis=1) > -0.77) & (shell[:, :, 1].min(axis=1) > 0.2)
    engine = shell[:, :, 0].max(axis=1) < -0.77
    mesh("cab", "paint", shell[cab])
    mesh("engine", "paint", np.concatenate([shell[engine], parts[3521], parts[12881]]))
    mesh("deck", "paint", shell[~(cab | engine)])
    mesh(
        "boom_brackets",
        "paint",
        np.concatenate([p for i, p in parts.items() if i < 120 or 3177 <= i < 3521]),
    )
    mesh("exhaust", "dark", np.concatenate([parts[12784], parts[931]]))
    rails = np.concatenate([parts[4833], parts[9144], parts[10984]])
    y = rails[:, :, 1]
    y[:] = np.interp(y, [y.min(), -1, 1.2446, y.max()], [-1.25, -1, 1.23, 1.25])
    mesh("handrails", "dark", rails)
    for side, sign in _SIDES:
        for i in range(7):
            ET.SubElement(
                upper,
                "geom",
                name=f"{side}_vent_{i}",
                type="box",
                material="dark",
                pos=f"-1.22 {sign * 1.227} {0.41 + 0.052 * i}",
                size=".285 .003 .013",
            )


def foundation(
    asset: ET.Element, base: ET.Element, upper: ET.Element, files: dict[str, bytes]
) -> None:
    def mesh(body, name, material, triangles):
        vertices, faces = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
        obj = BytesIO()
        np.savetxt(obj, vertices, fmt="v %.8g %.8g %.8g")
        np.savetxt(obj, faces.reshape(-1, 3) + 1, fmt="f %d %d %d")
        files[f"{name}.obj"] = obj.getvalue()
        ET.SubElement(asset, "mesh", name=name, file=f"{name}.obj", inertia="convex")
        ET.SubElement(body, "geom", name=name, type="mesh", mesh=name, material=material)

    _crawler(base, partial(mesh, base))
    _house(upper, partial(mesh, upper))
