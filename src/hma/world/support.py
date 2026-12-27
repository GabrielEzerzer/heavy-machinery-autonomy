"""A locked excavator supported by its two track soles on level rigid ground."""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from hma.machine.mass import GAUGE, SHOE_WIDTH, TUMBLER, full_inertia
from hma.world.balance import locked_mass
from hma.world.excavator import POSES, Excavator, inspector_xml
from hma.world.faults import MachineFault


def _vector(values):
    return " ".join(map(str, values))


def add_soles(base):
    for side, sign in (("left", 1), ("right", -1)):
        ET.SubElement(
            base,
            "geom",
            name=f"{side}_sole",
            type="box",
            pos=f"0 {sign * GAUGE / 2} .05",
            size=f"{TUMBLER} {SHOE_WIDTH / 2} .05",
            contype="1",
            conaffinity="1",
            group="3",
            rgba="0 0 0 0",
        )


def support_model(*, side_reach: bool = False) -> mj.MjModel:
    root, files = inspector_xml()
    rig = Excavator(source=(root, files))
    if side_reach and not rig.pose(np.radians((90, *POSES["Reach"][1:]))):
        raise MachineFault("Insufficient clearance at side reach")
    solid = locked_mass(rig.model, rig.data)
    world = root.find("worldbody")
    world.remove(world.find("geom[@name='datum']"))
    world.find("geom[@name='ground']").attrib.update(contype="1", conaffinity="1")
    parts = world.findall(".//body")
    for body in world.findall("body"):
        world.remove(body)
    base = ET.SubElement(world, "body", name="base", pos="0 0 .02")
    ET.SubElement(base, "freejoint")
    ET.SubElement(
        base,
        "inertial",
        mass=str(solid.mass),
        pos=_vector(solid.com),
        fullinertia=_vector(full_inertia(solid)),
    )
    for part in parts:
        name = part.get("name")
        body = base
        if name != "base":
            pose = rig.data.body(name)
            body = ET.SubElement(
                base, "body", name=name, pos=_vector(pose.xpos), quat=_vector(pose.xquat)
            )
        body.extend(part.findall("geom"))
        body.extend(part.findall("site"))
    add_soles(base)
    ET.SubElement(ET.SubElement(root, "keyframe"), "key")
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets=files)


def reactions(model: mj.MjModel, data: mj.MjData) -> tuple[float, float]:
    """Vertical left and right forces in newtons from the native snapshot's contact solve."""
    left, right = model.geom("left_sole").id, model.geom("right_sole").id
    loads = {left: 0.0, right: 0.0}
    wrench = np.empty(6)
    for i, contact in enumerate(data.contact):
        mj.mj_contactForce(model, data, i, wrench)
        vertical = contact.frame.reshape(3, 3)[:, 2] @ wrench[:3]
        a, b = contact.geom
        if b in loads:
            loads[b] += vertical
        elif a in loads:
            loads[a] -= vertical
    return float(loads[left]), float(loads[right])
