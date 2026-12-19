"""Locked ZX120 mass properties in the inspection frame, with empty bucket and full fuel.
KA-EN200ID pp. 4–6 and docs/machine.md give the weight budgets and proxy machine.
"""

from functools import lru_cache

import mujoco as mj
import numpy as np

from hma.machine import cylinders, mass
from hma.machine.mass import Solid, box, combine

PAYLOAD_CENTRE = (-0.4, 0, 0.55)


def _triangles(model, geom):
    mesh = model.mesh(geom.dataid[0])
    v, f = mesh.vertadr[0], mesh.faceadr[0]
    vertices = model.mesh_vert[v : v + mesh.vertnum[0]]
    faces = model.mesh_face[f : f + mesh.facenum[0]]
    rotation = np.empty(9)
    mj.mju_quat2Mat(rotation, geom.quat)
    return (vertices @ rotation.reshape(3, 3).T + geom.pos)[faces]


def _mesh_mass(kg, triangles, *, volume=False):
    """Integrate triangles or signed tetrahedra. The open tail seam lies at maximum X."""
    origin = np.array([triangles[:, :, 0].max(), 0, 0])
    rel = triangles - origin
    a, b, c = rel.transpose(1, 0, 2)
    if volume:
        weights = np.einsum("ij,ij->i", np.cross(a, b), c)
        n = 4
    else:
        weights = np.linalg.norm(np.cross(b - a, c - a), axis=1)
        n = 3
    weights /= weights.sum()
    sums = rel.sum(axis=1)
    centre = weights @ sums / n
    second = np.einsum("t,tvi,tvj->ij", weights, rel, rel) + (sums.T * weights) @ sums
    covariance = second / (n * (n + 1)) - np.outer(centre, centre)
    return Solid(kg, origin + centre, kg * (np.trace(covariance) * np.eye(3) - covariance))


def _shell(model, kg, *names):
    return _mesh_mass(kg, np.concatenate([_triangles(model, model.geom(name)) for name in names]))


def _lower(model):
    side = []
    for label in ("left", "right"):
        side.extend(
            [
                _shell(model, 300, f"{label}_frame"),
                _shell(model, mass.TRAVEL_MOTOR, f"{label}_sprocket"),
                _shell(model, mass.IDLER, f"{label}_idler"),
                _shell(model, 15, f"{label}_carrier"),
                _shell(
                    model,
                    mass.ROLLER * mass.ROLLERS,
                    *(f"{label}_roller_{i}" for i in range(mass.ROLLERS)),
                ),
            ]
        )
    chassis = mass.split("lower_frame") - sum(p.mass for p in side) - 100
    return combine(
        [
            *side,
            _shell(model, chassis, "chassis"),
            mass.ring(100, (0, 0, 0.72), 0.44),
            _shell(
                model, mass.TRACK_CHAINS, "left_shoes", "left_chain", "right_shoes", "right_chain"
            ),
        ]
    )


def _upper(model):
    tail = _triangles(model, model.geom("counterweight"))
    equipment = {
        "engine": box(534, (-1.25, 0, 0.55), (0.30, 0.75, 0.35)),
        "pumps": box(100, (-1.25, -0.95, 0.45), (0.20, 0.15, 0.15)),
        "hydraulic_tank": box(193, (-0.45, -0.9, 0.55), (0.30, 0.25, 0.40)),
        "fuel_tank": box(60 + mass.FUEL, (0.15, -0.9, 0.55), (0.30, 0.25, 0.40)),
        "control_valve": box(90, (-0.40, -0.25, 0.35), (0.20, 0.20, 0.15)),
        "swing_drive": box(150, (-0.15, 0.4, 0.35), (0.15, 0.15, 0.30)),
        "batteries": box(50, (0.65, -0.9, 0.35), (0.15, 0.20, 0.12)),
        "cab": _shell(model, 450, "cab", "cab_glass"),
        "covers": _shell(model, 300, "engine", "deck", "handrails", "exhaust"),
        "bearing": mass.ring(200, (0, 0, -0.1625), 0.50),
    }
    deck = mass.split("swing_frame") + mass.split("upper_rest") + mass.FUEL
    frame = deck - sum(p.mass for p in equipment.values())
    return combine(
        [
            *equipment.values(),
            box(frame, (-0.30, 0, 0), (1.35, 1.05, 0.11)),
            mass.point(mass.OPERATOR, (0.60, 0.72, 0.75)),
            _mesh_mass(mass.COUNTERWEIGHT_MASS, tail, volume=True),
        ]
    )


def _axial(kg, geom, end, radius_of_gyration):
    y = geom.pos[1]
    line = mass.rod(kg, (0, y, 0), (0, y, end))
    section = mass.ring(kg, line.com, radius_of_gyration)
    return Solid(kg, line.com, line.inertia + section.inertia)


def _cylinder(model, name, kg):
    barrels, rods = [], []
    each = kg / cylinders.COUNT[name]
    for suffix in ("_left", "_right") if name == "boom" else ("",):
        seal = model.geom(name + suffix + "_seal")
        shaft = model.geom(name + suffix + "_shaft")
        barrel = each * mass.BARREL_SHARE
        mouth = seal.pos[2] + seal.size[1]
        piston = shaft.pos[2] - shaft.size[1]
        barrels.append(_axial(barrel, seal, mouth, cylinders.BORE[name] / 2 + 0.007))
        rods.append(_axial(each - barrel, shaft, piston, shaft.size[0] / np.sqrt(2)))
    return combine(barrels), combine(rods)


@lru_cache(maxsize=1)
def _bodies(model):
    arm_cylinder, bucket_cylinder = 160, 100
    side_link, bucket_link = 25, 40
    bucket = np.concatenate(
        [
            _triangles(model, model.geom(i))
            for i in np.flatnonzero(model.geom_bodyid == model.body("bucket").id)
            if model.geom_type[i] == mj.mjtGeom.mjGEOM_MESH
        ]
    )
    bodies = {
        "base": _lower(model),
        "upper": _upper(model),
        "boom": _shell(model, mass.FRONT["boom"] - arm_cylinder, "boom"),
        "arm": _shell(model, mass.FRONT["arm"] - bucket_cylinder - side_link - bucket_link, "arm"),
        "bucket": _mesh_mass(mass.FRONT["bucket"], bucket, volume=True),
        "side_link": box(
            side_link, (cylinders.SIDE_LINK / 2, 0, 0), (cylinders.SIDE_LINK / 2, 0.095, 0.05)
        ),
        "bucket_link": box(
            bucket_link, (cylinders.H_LINK / 2, 0, 0), (cylinders.H_LINK / 2, 0.076, 0.05)
        ),
    }
    for name, kg in (
        ("boom", mass.BOOM_CYLINDERS),
        ("arm", arm_cylinder),
        ("bucket", bucket_cylinder),
    ):
        bodies[name + "_barrel"], bodies[name + "_rod"] = _cylinder(model, name, kg)
    return bodies


def locked_mass(model: mj.MjModel, data: mj.MjData) -> Solid:
    """Return kg, COM in m and central inertia in kg m² for the already posed fixed-base rig."""
    parts = []
    for name, local in _bodies(model).items():
        body = data.body(name)
        rotation = body.xmat.reshape(3, 3)
        parts.append(
            Solid(
                local.mass, body.xpos + rotation @ local.com, rotation @ local.inertia @ rotation.T
            )
        )
    return combine(parts)
