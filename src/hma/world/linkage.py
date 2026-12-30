"""Visual hydraulics and bucket linkage on the PWRI joint frames.
The boom and arm seals stand 1 mm proud of the original barrel meshes.
"""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from hma.machine import render
from hma.machine.cylinders import BORE, ROD, SIDE_LINK
from hma.machine.model import ASSETS


def _axial(body, name, y, start, end, radius, material):
    ET.SubElement(
        body,
        "geom",
        name=name,
        type="cylinder",
        fromto=f"0 {y} {start} 0 {y} {end}",
        size=str(radius),
        material=material,
    )


def _cross(body, name, y, half, radius, material):
    ET.SubElement(
        body,
        "geom",
        name=name,
        type="cylinder",
        fromto=f"0 {y - half} 0 0 {y + half} 0",
        size=str(radius),
        material=material,
    )


def _pin(body, name, half, radius, y=0.0):
    _cross(body, name + "_pin", y, half + 0.008, radius, "steel")
    for sign, side in ((-1, "right"), (1, "left")):
        seat = y + sign * (half + 0.002)
        _cross(body, f"{name}_{side}_cap", seat, 0.004, radius + 0.012, "dark")


def _cylinder(barrel, rod, name, y, mouth, length, radius, suffix=""):
    shaft = ROD[name] / 2
    tag = name + suffix
    _axial(barrel, tag + "_band", y, mouth - 0.106, mouth - 0.075, radius + 0.004, "paint")
    _axial(barrel, tag + "_gland", y, mouth - 0.065, mouth - 0.01, radius - 0.006, "paint")
    _axial(barrel, tag + "_seal", y, mouth - 0.013, mouth, radius - 0.018, "dark")
    _axial(rod, tag + "_shaft", y, -length, -0.05, shaft, "steel")
    neck = 0.08 if name == "bucket" else 0.104
    _axial(rod, tag + "_neck", y, -neck, -0.05, shaft + 0.008, "paint")


def _side_plates():
    """Keep the two plates. V1 includes through-pins at both ends that foul the rod eye."""
    lines = (ASSETS / "side_link.obj").read_text(encoding="ascii").splitlines()
    vertices = np.array([s.split()[1:] for s in lines if s.startswith("v ")], float)
    faces = np.array(
        [[int(p.split("/")[0]) - 1 for p in s.split()[1:]] for s in lines if s.startswith("f ")]
    )
    y = vertices[:, 1]
    keep = (np.abs(y[faces]) < 0.1).all(axis=1)
    y += 0.001 * np.sign(y)
    ids, index = np.unique(faces[keep], return_inverse=True)
    points = "".join(f"v {x} {y} {z}\n" for x, y, z in vertices[ids])
    return (points + "".join(f"f {a} {b} {c}\n" for a, b, c in index.reshape(-1, 3) + 1)).encode()


def linkage(asset: ET.Element, worldbody: ET.Element, files: dict[str, bytes]) -> None:
    parts = {
        name: ET.SubElement(worldbody, "body", name=name, mocap="true") for name, *_ in render.PARTS
    }

    def shell(name, *positions, scale="1 1 1"):
        filename = name + ".obj"
        files[filename] = (
            _side_plates() if name == "side_link" else (ASSETS / filename).read_bytes()
        )
        ET.SubElement(asset, "mesh", name=name, file=filename, inertia="shell", scale=scale)
        for pos in positions:
            ET.SubElement(parts[name], "geom", type="mesh", mesh=name, material="paint", pos=pos)

    shell("boom_barrel", "0.001174 -0.00005 0")
    shell("arm_barrel", "0.0012 0.001012 0", scale="1 0.985 1")
    shell("side_link", "0 0 0")
    for sign in (-1, 1):
        for x in (0, SIDE_LINK):
            ET.SubElement(
                parts["side_link"],
                "geom",
                type="cylinder",
                material="steel",
                pos=f"{x} {sign * 0.107} 0",
                size=".046 .01",
                zaxis="0 1 0",
            )
    shell("bucket_link", "0 -0.064 0", "0 0.064 0", scale="1 0.15 1")
    ET.SubElement(
        parts["bucket_link"],
        "geom",
        type="box",
        pos="0.22 0 0",
        size="0.09 0.06 0.028",
        material="paint",
    )

    for joint, name, half, radius in (
        ("boom", "boom_root", 0.379, 0.049),
        ("arm", "elbow", 0.227, 0.038),
        ("bucket", "wrist", 0.140, 0.035),
    ):
        _pin(worldbody.find(f".//body[@name='{joint}']"), name, half, radius)

    for side, y in (("left", 0.273885), ("right", -0.273885)):
        _cylinder(
            parts["boom_barrel"],
            parts["boom_rod"],
            "boom",
            y,
            1.338808,
            1.223772,
            0.0675,
            "_" + side,
        )
        _pin(parts["boom_barrel"], "boom_foot_" + side, 0.076, 0.039, y)
    _pin(parts["boom_rod"], "boom_rod", 0.349, 0.043)
    _cylinder(parts["arm_barrel"], parts["arm_rod"], "arm", 0, 1.486122, 1.403231, 0.09)
    _cross(parts["arm_rod"], "arm_eye", 0, 0.055, 0.072, "paint")
    _pin(parts["arm_barrel"], "arm_head", 0.137, 0.035)
    _pin(parts["arm_rod"], "arm_rod", 0.097, 0.032)

    barrel, rod = parts["bucket_barrel"], parts["bucket_rod"]
    radius = BORE["bucket"] / 2 + 0.014
    _cross(barrel, "bucket_head_eye", 0, 0.046, 0.068, "paint")
    _axial(barrel, "bucket_head_neck", 0, 0.03, 0.16, 0.044, "paint")
    _axial(barrel, "bucket_tube", 0, 0.14, 1.204, radius, "paint")
    _cylinder(barrel, rod, "bucket", 0, 1.264323, 1.010001, radius)
    _cross(rod, "bucket_rod_eye", 0, 0.05, 0.065, "paint")
    _pin(barrel, "bucket_head", 0.077, 0.031)
    _pin(rod, "coupler", 0.117, 0.033)
    _pin(parts["side_link"], "side_link", 0.117, 0.033)
    _pin(parts["bucket_link"], "link", 0.140, 0.035)


def sync_linkage(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    pins = render.pin_positions(model, data, "")
    axis = data.body("upper").xmat.reshape(3, 3)[:, 1]
    frames = {}
    for name, anchor, start, end, _ in render.PARTS:
        if (start, end) not in frames:
            frame = render._frame(pins[end] - pins[start], axis, name in render.ALONG_Z)
            frames[start, end] = np.empty(4)
            mujoco.mju_mat2Quat(frames[start, end], frame.ravel())
        index = model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)]
        data.mocap_pos[index] = pins[anchor]
        data.mocap_quat[index] = frames[start, end]
