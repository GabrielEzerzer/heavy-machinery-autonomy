"""Independent weight, shape and rigid transformation checks for the posed machine."""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import pytest

from hma.world.balance import _bodies, _mesh_mass, _triangles, locked_mass
from hma.world.bucket import bucket
from hma.world.excavator import POSES, Excavator


@pytest.fixture(scope="module")
def machine():
    return Excavator()


def test_weight_budgets(machine):
    parts = _bodies(machine.model)

    def total(*names):
        return sum(parts[name].mass for name in names)

    assert total("base", "upper", "boom_barrel", "boom_rod") == pytest.approx(9500 + 205 + 75)
    assert total("boom_barrel", "boom_rod") == pytest.approx(240)
    assert total("boom", "arm_barrel", "arm_rod") == pytest.approx(1220)
    assert total("arm", "bucket_barrel", "bucket_rod", "side_link", "bucket_link") == pytest.approx(
        600
    )
    assert total("bucket") == 400
    for part in parts.values():
        a, b, c = np.linalg.eigvalsh(part.inertia)
        assert part.mass > 0 and a > 0 and a + b > c


def test_bucket_against_compiler(machine):
    root = ET.fromstring("""
    <mujoco>
      <asset><material name="paint"/><material name="dark"/><material name="steel"/></asset>
      <worldbody><body><freejoint/></body></worldbody>
    </mujoco>
    """)
    files = {}
    bucket(root.find("asset"), root.find("worldbody/body"), files)
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets=files)
    part = _bodies(machine.model)["bucket"]
    rotation = np.empty(9)
    mj.mju_quat2Mat(rotation, model.body_iquat[1])
    axes = rotation.reshape(3, 3)
    expected = axes @ np.diag(model.body_inertia[1]) @ axes.T * 400 / model.body_mass[1]
    np.testing.assert_allclose(part.com, model.body_ipos[1], atol=1e-6)
    np.testing.assert_allclose(part.inertia, expected, atol=1e-4)


def test_tail_closes_at_the_engine_seam(machine):
    m = machine.model
    triangles = _triangles(m, m.geom("counterweight"))
    points, indices = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    faces = indices.reshape(-1, 3)
    edges = np.stack((faces, np.roll(faces, -1, axis=1)), axis=2).reshape(-1, 2)
    unique, counts = np.unique(np.sort(edges, axis=1), return_counts=True, axis=0)
    assert counts.max() == 2
    seam = points[unique[counts == 1]]
    np.testing.assert_allclose(seam[:, :, 0], points[:, 0].max(), atol=2e-6)
    tail = _mesh_mass(2450, triangles, volume=True)
    np.testing.assert_allclose(tail.com, [-1.85, 0, 0.42], atol=0.005)


def _at_origin(part):
    x, y, z = part.com
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return part.inertia + part.mass * cross.T @ cross


@pytest.mark.parametrize("preset", ["Ready", "Reach"])
def test_swing_about_fixed_base(machine, preset):
    m, d = machine.model, machine.data
    base = _bodies(m)["base"]
    pose = np.radians(POSES[preset])
    assert machine.pose(pose)
    forward = locked_mass(m, d)
    pose[0] = np.pi / 2
    assert machine.pose(pose)
    sideways = locked_mass(m, d)
    for part in (forward, sideways):
        assert part.mass == pytest.approx(12000)
        np.testing.assert_allclose(part.inertia, part.inertia.T, atol=1e-9)
        a, b, c = np.linalg.eigvalsh(part.inertia)
        assert a > 0 and a + b > c
    turn = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    fixed = base.mass * base.com
    np.testing.assert_allclose(
        sideways.mass * sideways.com - fixed, turn @ (forward.mass * forward.com - fixed), atol=1e-8
    )
    np.testing.assert_allclose(
        _at_origin(sideways) - _at_origin(base),
        turn @ (_at_origin(forward) - _at_origin(base)) @ turn.T,
        atol=1e-8,
    )


def test_extension(machine):
    machine.reset()
    ready = locked_mass(machine.model, machine.data)
    assert machine.pose(np.radians(POSES["Reach"]))
    reach = locked_mass(machine.model, machine.data)
    assert reach.com[0] > ready.com[0] + 0.15
    assert reach.com[2] < ready.com[2] - 0.08
    assert reach.inertia[2, 2] > 1.3 * ready.inertia[2, 2]


def test_cylinder_centres_follow_pins(machine):
    m, d = machine.model, machine.data
    parts = _bodies(m)
    for preset in ("Ready", "Reach"):
        assert machine.pose(np.radians(POSES[preset]))
        for joint, mouth, length in (
            ("boom", 1.338808, 1.223772),
            ("arm", 1.486122, 1.403231),
            ("bucket", 1.264323, 1.010001),
        ):
            barrel, rod = joint + "_barrel", joint + "_rod"
            start, end = d.body(barrel).xpos, d.body(rod).xpos
            axis = (end - start) / np.linalg.norm(end - start)
            for name, expected in (
                (barrel, start + axis * mouth / 2),
                (rod, end - axis * length / 2),
            ):
                body = d.body(name)
                centre = body.xpos + body.xmat.reshape(3, 3) @ parts[name].com
                np.testing.assert_allclose(centre, expected, atol=1e-8)
