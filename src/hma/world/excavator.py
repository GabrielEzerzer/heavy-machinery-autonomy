"""Stationary ZX120 inspection rig. Poses are prescribed in radians without a dynamics step."""

import xml.etree.ElementTree as ET
from copy import deepcopy
from functools import cache

import mujoco as mj
import numpy as np

from hma.machine import kinematics
from hma.machine.collision import boom_pieces
from hma.machine.model import ASSETS
from hma.world.bucket import bucket
from hma.world.faults import MachineFault
from hma.world.foundation import foundation
from hma.world.linkage import linkage, sync_linkage
from hma.world.physics import scene_xml

POSES = {
    "Ready": (0, -35, 105, 47),
    "Reach": (0, -10.5214, 30, -19.4786),
    "High": (0, -70, 30, -33),
    "Dump": (0, -70, 30, 130),
    "Depth": (0, 44, 46, 0),
    "Grade": (0, -0.495302, 30, -19.4786),
}


def _clearance_shapes(asset, base, upper, boom):
    hidden = dict(group="3", rgba="0 0 0 0")
    for y in (-0.995, 0.995):
        ET.SubElement(base, "geom", type="box", pos=f"0 {y} .395", size="1.79 .25 .395", **hidden)
    ET.SubElement(base, "geom", type="box", pos="0 0 .65", size=".78 .75 .23", **hidden)
    ET.SubElement(
        upper,
        "geom",
        name="house_guard",
        type="box",
        pos="-.465 0 .815",
        size="1.665 1.25 .925",
        **hidden,
    )
    for name, points in boom_pieces().items():
        ET.SubElement(asset, "mesh", name=name, vertex=" ".join(map(str, points.ravel())))
        ET.SubElement(boom, "geom", type="mesh", mesh=name, **hidden)


@cache
def _foundation():
    """The foundation's meshes never change, so they are made once. Callers copy the parts."""
    parts, files = [ET.Element("part") for _ in range(3)], {}
    foundation(*parts, files)
    return parts, files


def inspector_xml() -> tuple[ET.Element, dict[str, bytes]]:
    root = ET.fromstring(scene_xml("empty"))
    root.remove(root.find("keyframe"))
    root.find("statistic").attrib.update(center="2 0 1.8", extent="11")
    root.find("default/geom").attrib.update(mass="0", contype="0", conaffinity="0")
    visual = root.find("visual")
    visual.find("quality").set("shadowsize", "4096")
    visual.find("headlight").attrib.update(ambient=".31 .33 .36", diffuse=".21 .21 .21")
    ET.SubElement(visual, "map", znear=".002", fogstart="1.6", fogend="4", shadowscale="1.2")
    asset = root.find("asset")
    asset.find("material[@name='steel']").attrib.update(
        rgba=".68 .73 .78 1", specular=".95", shininess=".65"
    )
    for name, rgb in (
        ("paint", ".8 .81 .83"),
        ("dark", ".17 .21 .25"),
        ("glass", ".16 .27 .33"),
        ("track", ".32 .35 .38"),
    ):
        ET.SubElement(asset, "material", name=name, rgba=f"{rgb} 1", specular=".3")
    ET.SubElement(
        asset,
        "texture",
        type="skybox",
        builtin="gradient",
        rgb1=".31 .4 .52",
        rgb2=".8 .85 .88",
        width="256",
        height="1536",
    )
    world = root.find("worldbody")
    world.find("geom").set("group", "2")
    ET.SubElement(
        world,
        "geom",
        name="datum",
        type="box",
        pos="0 0 -.03",
        size="1.85 1.33 .03",
        material="floor",
        group="4",
    )
    world.find("light").attrib.update(pos="6 4 9", dir="-6 -4 -9", diffuse=".67 .65 .61")
    ET.SubElement(
        world,
        "light",
        type="directional",
        pos="-4 -5 3",
        dir="4 5 -3",
        diffuse=".37 .4 .44",
        specular=".25 .25 .25",
        castshadow="false",
    )
    files = {}
    base = ET.SubElement(world, "body", name="base")
    upper = ET.SubElement(base, "body", name="upper", pos=f"0 0 {kinematics.SWING_HEIGHT}")
    ET.SubElement(upper, "joint", name="swing", axis="0 0 1")
    parts, made = _foundation()
    for target, part in zip((asset, base, upper), parts, strict=True):
        target.extend(deepcopy(part))
    files.update(made)
    parent = upper
    offsets = (kinematics.BOOM_PIVOT, (0, 0, kinematics.BOOM_LENGTH), (0, 0, kinematics.ARM_LENGTH))
    for (name, limits), offset in zip(kinematics.JOINT_LIMITS.items(), offsets, strict=True):
        body = ET.SubElement(parent, "body", name=name, pos=" ".join(map(str, offset)))
        if name == "boom":
            body.set("quat", "1 0 1 0")
        ET.SubElement(body, "joint", name=name, axis="0 1 0", range=" ".join(map(str, limits)))
        if name == "bucket":
            bucket(asset, body, files)
        else:
            filename = name + ".obj"
            files[filename] = (ASSETS / filename).read_bytes()
            ET.SubElement(asset, "mesh", name=name, file=filename, inertia="convex")
            ET.SubElement(body, "geom", name=name, type="mesh", mesh=name, material="paint")
        parent = body
    for body in (upper, *upper.findall(".//body[joint]")):
        ET.SubElement(body, "inertial", pos="0 0 0", mass="1", diaginertia="1 1 1")
    linkage(asset, world, files)
    _clearance_shapes(asset, base, upper, upper.find("body[@name='boom']"))
    ET.SubElement(root, "compiler", angle="radian")
    return root, files


class Excavator:
    def __init__(self, *, source=None):
        root, files = source or inspector_xml()
        self.model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets=files)
        self.data = mj.MjData(self.model)
        m = self.model
        guards = np.flatnonzero((m.geom_group == 3) & (m.geom_bodyid == m.body("base").id))
        moving = ("arm", "bucket", "bucket_barrel", "bucket_rod", "bucket_link", "side_link")
        tool = np.flatnonzero(np.isin(m.geom_bodyid, [m.body(name).id for name in moving]))
        boom = np.flatnonzero((m.geom_group == 3) & (m.geom_bodyid == m.body("boom").id))
        self._moving = np.concatenate((boom, tool))
        self._pairs = [(i, j) for i in self._moving for j in guards]
        self._pairs.extend((i, m.geom("house_guard").id) for i in tool)
        self.reset()

    def reset(self):
        if not self.pose(np.radians(POSES["Ready"])):
            raise MachineFault("Insufficient clearance at reset")

    def _place(self, q):
        self.data.qpos[:] = q
        mj.mj_kinematics(self.model, self.data)
        sync_linkage(self.model, self.data)
        mj.mj_fwdPosition(self.model, self.data)

    def pose(self, angles):
        """Set a static pose. Keep the last clear pose and return False on interference."""
        q = np.asarray(angles, dtype=float)
        if q.shape != (4,) or not np.isfinite(q).all() or not kinematics.within_limits(q):
            raise ValueError("Expected finite swing, boom, arm and bucket angles within travel")
        previous = self.data.qpos.copy()
        self._place(q)
        if any(
            mj.mj_geomDistance(self.model, self.data, i, j, 0.01, None) < 0.001
            for i, j in self._pairs
        ):
            self._place(previous)
            return False
        return True

    @property
    def below_grade(self):
        ground = self.model.geom("ground").id
        return any(
            mj.mj_geomDistance(self.model, self.data, i, ground, 0.01, None) < -0.001
            for i in self._moving
        )
