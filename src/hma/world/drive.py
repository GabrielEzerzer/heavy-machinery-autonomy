"""ZX120 roller contacts and provisional travel limits from KA-EN200ID, printed page 5.
Each side gets half the traction and half the assumed 70% efficient travel power.
"""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from hma.machine.mass import GAUGE, TRACK_CHAINS, TUMBLER

RADIUS = 0.35
FRICTION = 0.565
SPEED = 5.5 / 3.6
TRACTION = 102_000 / 2
POWER = 65_000 * 0.7 / 2
ROLLERS = 5
ARMATURE = TRACK_CHAINS / (2 * ROLLERS) * RADIUS**2
TORQUE = TRACTION * RADIUS / ROLLERS


def _section(root, name):
    child = root.find(name)
    return ET.SubElement(root, name) if child is None else child


def add_tracks(root: ET.Element, base: ET.Element) -> None:
    """Append left then right, rear to front. Reserve ten kg in the base mass budget.

    Soft normal impedance shares the load in a skid. The global friction impedance
    ratio limits creep, with a slower tangential response on the ground plane.
    """
    _section(root, "option").attrib.update(impratio="100", cone="elliptic")
    motors = _section(root, "actuator")
    couplings = _section(root, "equality")
    pairs = _section(root, "contact")
    for side, y in (("left", GAUGE / 2), ("right", -GAUGE / 2)):
        for i, x in enumerate(np.linspace(-TUMBLER, TUMBLER, ROLLERS)):
            name = f"{side}_{i}"
            wheel = ET.SubElement(base, "body", name=name, pos=f"{x} {y} {RADIUS}")
            ET.SubElement(
                wheel, "joint", name=name, type="hinge", axis="0 1 0", armature=str(ARMATURE)
            )
            ET.SubElement(
                wheel,
                "geom",
                name=name,
                type="sphere",
                size=str(RADIUS),
                mass="1",
                group="3",
                rgba="0 0 0 0",
                contype="1",
                conaffinity="1",
                priority="1",
                condim="3",
                friction=str(FRICTION),
                solref=".012 1",
                solimp=".999 .999 .001",
            )
            ET.SubElement(
                pairs,
                "pair",
                geom1="ground",
                geom2=name,
                friction=f"{FRICTION} {FRICTION}",
                solref=".05 .4",
                solreffriction=".8 1",
                solimp=".1 .1 .001",
            )
            if i:
                ET.SubElement(
                    couplings,
                    "joint",
                    joint1=name,
                    joint2=f"{side}_0",
                    solref=".012 1",
                    solimp=".9999 .9999 .001",
                )
            ET.SubElement(
                motors, "motor", name=name, joint=name, gear="1", forcerange=f"{-TORQUE} {TORQUE}"
            )


def drive_torques(
    model: mj.MjModel, data: mj.MjData, left: float | None, right: float | None
) -> np.ndarray:
    """Return ten motor torques in Nm for signed m/s demands. Zero brakes and None coasts.

    The brake carries 80% of the last solved belt load to reduce creep. Never motor
    through zero. Reserve half a servo period of unloaded acceleration for midpoint
    power. Keep the 256 Hz controller gains when refining the physics timestep.
    """
    omega = data.qvel[-2 * ROLLERS :].reshape(2, ROLLERS)
    demand = np.zeros_like(omega)
    period = max(1 / 256, model.opt.timestep)
    for i, speed in enumerate((left, right)):
        if speed is None:
            continue
        if not np.isfinite(speed):
            raise ValueError("Expected finite track speeds")
        target = np.clip(speed, -SPEED, SPEED) / RADIUS
        demand[i] = ARMATURE * (target - omega[i]) / period
        if speed == 0:
            load = data.qfrc_constraint[-2 * ROLLERS :].reshape(2, ROLLERS)[i].mean()
            demand[i] -= 0.8 * load
            demand[i, demand[i] * omega[i] > 0] = 0
    speed_bound = np.abs(omega) + 0.5 * period * TORQUE / ARMATURE
    limit = np.minimum(TORQUE, POWER / ROLLERS / speed_bound)
    return np.clip(demand, -limit, limit).ravel()
