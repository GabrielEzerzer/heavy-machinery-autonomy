"""Free ZX120 with force-limited implements and swing (KA-EN200ID, pp. 4–5).
The cylinders and four-bar carry Ready inertias on rigid links while the visuals follow the pins.
"""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from hma.hydraulics.circuit import SWING_SPEED, SWING_TORQUE
from hma.machine import BODY_NAMES, JOINT_NAMES, cylinders, kinematics, mass
from hma.world.balance import PAYLOAD_CENTRE, _bodies
from hma.world.excavator import Excavator, inspector_xml
from hma.world.linkage import sync_linkage
from hma.world.support import _vector

_ATTACHED = {
    "base": (),
    "upper": ("boom_barrel",),
    "boom": ("boom_rod", "arm_barrel"),
    "arm": ("arm_rod", "bucket_barrel", "side_link"),
    "bucket": ("bucket_rod", "bucket_link"),
}
_AREAS = np.array([cylinders.areas(j) for j in cylinders.CYLINDER_JOINTS])
_SPEED = np.array([SWING_SPEED, 0.35, 0.6, 0.8])
_ACCELERATION = np.array([0.4, 0.6, 1.2, 2.0])
_VISCOUS_DAMPING = (500, 3000, 1500, 500)
_ROLLER_MASS = 10 * 1.0


def _relative(part, source, parent):
    axes = parent.xmat.reshape(3, 3).T
    rotation = axes @ source.xmat.reshape(3, 3)
    centre = axes @ (source.xpos - parent.xpos) + rotation @ part.com
    return mass.Solid(part.mass, centre, rotation @ part.inertia @ rotation.T)


def _inertials(base, rig, payload_kg, tracks):
    parts = _bodies(rig.model)
    for name in BODY_NAMES:
        body = base if name == "base" else base.find(f".//body[@name='{name}']")
        if name != "base":
            body.remove(body.find("inertial"))
        solids = [parts[name]]
        parent = rig.data.body(name)
        for part in _ATTACHED[name]:
            solids.append(_relative(parts[part], rig.data.body(part), parent))
        if name == "bucket":
            solids.append(mass.point(payload_kg, PAYLOAD_CENTRE))
        solid = mass.combine(solids)
        if name == "base" and tracks:
            kg = solid.mass - _ROLLER_MASS
            solid = mass.Solid(kg, solid.com, solid.inertia * (kg / solid.mass))
        ET.SubElement(
            body,
            "inertial",
            mass=str(solid.mass),
            pos=_vector(solid.com),
            fullinertia=_vector(mass.full_inertia(solid)),
        )


def _soles(base):
    for side, sign in (("left", 1), ("right", -1)):
        ET.SubElement(
            base,
            "geom",
            name=f"{side}_sole",
            type="box",
            pos=f"0 {sign * mass.GAUGE / 2} .05",
            size=f"{mass.TUMBLER} {mass.SHOE_WIDTH / 2} .05",
            contype="1",
            conaffinity="1",
            group="3",
            rgba="0 0 0 0",
        )


def articulated_model(payload_kg=0.0, *, tracks=False, soil_dx=None) -> mj.MjModel:
    """The retained load is a point fixed inside the bucket. Key 0 starts on grade."""
    if not np.isfinite(payload_kg) or payload_kg < 0:
        raise ValueError("Expected a finite nonnegative payload in kg")
    root, files = inspector_xml()
    rig = Excavator(source=(root, files))
    world = root.find("worldbody")
    world.remove(world.find("geom[@name='datum']"))
    world.find("geom[@name='ground']").attrib.update(contype="1", conaffinity="3")
    base = world.find("body[@name='base']")
    ET.SubElement(base, "freejoint", name="base")
    _inertials(base, rig, payload_kg, tracks)
    for name in cylinders.CYLINDER_JOINTS:
        body = base.find(f".//body[@name='{name}']")
        for geom in body.findall("geom[@type='mesh']"):
            if geom.get("group") != "3":
                geom.set("contype", "2")
    actuators = ET.SubElement(root, "actuator")
    for name, damping in zip(JOINT_NAMES, _VISCOUS_DAMPING, strict=True):
        base.find(f".//joint[@name='{name}']").set("damping", str(damping))
        ET.SubElement(actuators, "motor", name=name, joint=name, gear="1")
    if tracks:
        from hma.world.drive import add_tracks

        add_tracks(root, base)
        if soil_dx is not None:
            from hma.world.surface import add_surface

            if payload_kg or soil_dx not in (0.1, 0.05):
                raise ValueError("Digging requires an empty tool and 100 or 50 mm cells")
            root.remove(root.find("contact"))
            world.remove(world.find("geom[@name='ground']"))
            for geom in world.iter("geom"):
                geom.attrib.update(contype="0", conaffinity="0")
            add_surface(root, soil_dx)
    else:
        if soil_dx is not None:
            raise ValueError("Deformable ground requires moving tracks")
        _soles(base)
    ET.SubElement(
        ET.SubElement(root, "keyframe"),
        "key",
        name="Ready",
        mpos=_vector(rig.data.mocap_pos.ravel()),
        mquat=_vector(rig.data.mocap_quat.ravel()),
    )
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets=files)
    model.key_qpos[0, 7:11] = rig.data.qpos
    return model


def sync(model: mj.MjModel, data: mj.MjData) -> None:
    """Refresh all linkage transforms and the native snapshot after a step or state transfer."""
    mj.mj_kinematics(model, data)
    sync_linkage(model, data)
    mj.mj_forward(model, data)


def _bounded_torques(q, demand):
    lever = np.array(
        [
            cylinders.cylinder_length(name, angle)[1]
            for name, angle in zip(cylinders.CYLINDER_JOINTS, q[1:], strict=True)
        ]
    )
    push, pull = cylinders.MAIN_RELIEF * _AREAS.T
    force = np.clip(demand[1:] / lever, -pull, push)
    return np.r_[np.clip(demand[0], -SWING_TORQUE, SWING_TORQUE), force * lever]


def joint_torques(model: mj.MjModel, data: mj.MjData, target, *, compensation=0.0) -> np.ndarray:
    """Bound a critically damped tracking request at the current, forwarded snapshot."""
    target = np.asarray(target, float)
    if (
        target.shape != (4,)
        or not np.isfinite(target).all()
        or not kinematics.within_limits(target)
    ):
        raise ValueError("Expected finite swing, boom, arm and bucket angles within travel")
    q = data.qpos[7:11]
    error = target - q
    limit = np.minimum(_SPEED, np.sqrt(_ACCELERATION * np.abs(error)))
    speed = np.clip(5 * error, -limit, limit)
    acceleration = np.zeros(model.nv)
    acceleration[6:10] = np.clip(20 * (speed - data.qvel[6:10]), -_ACCELERATION, _ACCELERATION)
    effort = np.empty(model.nv)
    mj.mj_mulM(model, data, effort, acceleration)
    return _bounded_torques(q, effort[6:10] + data.qfrc_bias[6:10] + compensation)
