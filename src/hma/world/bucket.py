"""ZX120 bucket visuals. Profiles are in millimetres in the wrist frame, with Y across the lip."""

from xml.etree.ElementTree import Element, SubElement

import numpy as np

from hma.machine.cylinders import xz
from hma.machine.kinematics import BUCKET_LENGTH


def _loft(sections, *, closed=False) -> bytes:
    rings = np.asarray(sections, float) / 1000
    count, width, _ = rings.shape
    vertices = rings.reshape(-1, 3)
    faces = []
    for i in range(count if closed else count - 1):
        a, b = i * width, (i + 1) % count * width
        for j in range(width):
            k = (j + 1) % width
            faces.extend([(a + j, a + k, b + k), (a + j, b + k, b + j)])
    if not closed:
        n = len(vertices)
        vertices = np.vstack((vertices, rings[0].mean(0), rings[-1].mean(0)))
        for j in range(width):
            k = (j + 1) % width
            faces.extend([(n, k, j), (n + 1, n - width + j, n - width + k)])
    triangles = np.array(faces)
    a, b, c = vertices[triangles].transpose(1, 0, 2)
    if (np.cross(a, b) * c).sum() < 0:
        triangles = triangles[:, ::-1]
    points = "".join(f"v {x:.8f} {y:.8f} {z:.8f}\n" for x, y, z in vertices)
    return (points + "".join(f"f {a} {b} {c}\n" for a, b, c in triangles + 1)).encode()


def _section(profile, y):
    return [(x, y, z) for x, z in profile]


def _plate(profile, width):
    return _loft([_section(profile, y) for y in (-width / 2, width / 2)])


def _strip(profile, width, thickness, start=0):
    tangent = np.gradient(profile, axis=0)
    normal = tangent[:, [1, 0]] * [1, -1] / np.linalg.norm(tangent, axis=1)[:, None]
    base = profile + start * normal
    offset = base + thickness * normal
    return _loft(
        [
            [(x, -width / 2, z), (x, width / 2, z), (u, width / 2, v), (u, -width / 2, v)]
            for (x, z), (u, v) in zip(base, offset, strict=True)
        ]
    )


def _circle(start, stop, count):
    angle = np.deg2rad(np.linspace(start, stop, count))
    return np.column_stack((np.cos(angle), np.sin(angle)))


def _ear(pin, outline):
    radial = np.asarray(outline) - pin
    hole = pin + 58 * radial / np.linalg.norm(radial, axis=1)[:, None]
    return _loft(
        [_section(outline, -12), _section(outline, 12), _section(hole, 12), _section(hole, -12)],
        closed=True,
    )


def _tooth_section(x, z, width, height):
    w, h = width / 2, height / 2
    bevel = min(9, h / 2)
    corners = [
        (-w + bevel, -h),
        (w - bevel, -h),
        (w, -h + bevel),
        (w, h - bevel),
        (w - bevel, h),
        (-w + bevel, h),
        (-w, h - bevel),
        (-w, -h + bevel),
    ]
    return [(x - 0.6 * t, y, z + 0.8 * t) for y, t in corners]


def bucket(asset: Element, body: Element, files: dict[str, bytes]) -> None:
    def part(name, mesh, material="paint", positions=(0,)):
        key = f"bucket_{name}"
        files[key + ".obj"] = mesh
        SubElement(asset, "mesh", name=key, file=key + ".obj", inertia="exact")
        for i, y in enumerate(positions, 1):
            SubElement(
                body,
                "geom",
                name=key if len(positions) == 1 else f"{key}_{i}",
                type="mesh",
                mesh=key,
                material=material,
                pos=f"0 {y / 1000} 0",
            )

    crown = [
        (-40, 124),
        (-68, 76),
        (-120, 10),
        (-158, -16),
        (-194, -22),
        (-231, -13),
        (-335, 40),
        (-420, 72),
        (-518, 94),
    ]
    bend = (-455, 425) + 337 * _circle(-105, -232, 29)
    back = np.vstack((crown, bend, (-300, 969)))
    part("shell", _strip(back, 800, 20))
    cheek = np.vstack((back, (-163, 1060), (-49, 1072), (-114, 795), (-98, 509)))
    part("cheek", _plate(cheek, 18), positions=(-409, 409))
    rim = np.array([(-40, 124), (-98, 509), (-114, 795), (-89, 900)])
    part("rim", _strip(rim, 7, -60), positions=(-421.5, 421.5))
    part("runner", _strip(back[18:], 62, -12), "dark", (-323, 0, 323))
    part("seam", _strip(back[1:], 10, 9, 18), "steel", (-396, 396))
    header = [(-89, 80), (-57, 78), (-24, 126), (-51, 145)]
    part("header", _plate(header, 800))
    blade = [(-330, 960), (-304, 935), (-119, 1054), (-139, 1083), (-164, 1081)]
    part("blade", _plate(blade, 850), "dark")
    cutter = [
        (-148, 752),
        (-106, 770),
        (-36, 951),
        (-46, 1094),
        (-166, 1062),
        (-274, 985),
        (-177, 902),
    ]
    part("cutter", _plate(cutter, 39), "dark", (-437.5, 437.5))
    edge = [(-99, 820), (-36, 951), (-46, 1094), (-146, 1067), (-106, 990)]
    part("cutter_edge", _plate(edge, 28), "steel", (-471, 471))
    for i, point in enumerate([(-127, 851), (-149, 962), (-203, 990)], 1):
        part(f"cutter_bolt_{i}", _plate(point + 16 * _circle(0, 300, 6), 12), "steel", (-463, 463))

    link = xz("link_pin") * 1000
    wrist = np.zeros(2)
    link_outline = [
        *(link + 82 * _circle(170, 286, 15)),
        (-246, -150),
        (-178, -114),
        (-178, -10),
        (-267, 9),
        (-365, 59),
        (-474, 88),
    ]
    wrist_outline = [
        *(82 * _circle(-95, 35, 16)),
        (17, 128),
        (-52, 124),
        (-112, 31),
        (-178, -10),
        (-178, -114),
        (-88, -92),
    ]
    ring = _circle(0, 360, 41)[:-1]
    boss = [
        (36, -18),
        (48, -18),
        (48, -21),
        (61, -21),
        (65, -17),
        (65, 17),
        (61, 21),
        (48, 21),
        (48, 18),
        (36, 18),
    ]
    for name, pin, outline in (("link", link, link_outline), ("wrist", wrist, wrist_outline)):
        part(name + "_ear", _ear(pin, outline), positions=(-110, 110))
        sleeve = [_section(pin + r * ring, y) for r, y in boss]
        part(name + "_boss", _loft(sleeve, closed=True), "steel", (-117, 117))

    teeth = (-354, -177, 0, 177, 354)
    adapter = [
        _tooth_section(-294, 971, 64, 34),
        _tooth_section(-168, 1056, 90, 84),
        _tooth_section(-118, 1107, 68, 51),
    ]
    part("adapter", _loft(adapter), "dark", teeth)
    tip = BUCKET_LENGTH * 1000
    tooth = [
        _tooth_section(-128, 1098, 82, 77),
        _tooth_section(-88, 1146, 80, 68),
        _tooth_section(-31, tip - 21, 64, 29),
        _tooth_section(6, tip - 8, 57, 20),
    ]
    part("tooth", _loft(tooth), "steel", teeth)
    for i, y in enumerate(teeth, 1):
        SubElement(
            body,
            "site",
            name=f"bucket_tooth_{i}",
            pos=f"0 {y / 1000} {BUCKET_LENGTH}",
            size=".005",
            rgba="0 0 0 0",
        )
    SubElement(
        body,
        "site",
        name="bucket_tip",
        pos=f"0 0 {BUCKET_LENGTH}",
        size=".005",
        quat="0.906308 0 0.422618 0",
        rgba="0 0 0 0",
    )
