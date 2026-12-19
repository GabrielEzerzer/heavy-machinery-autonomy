from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
import pytest

from hma.machine.cylinders import xz
from hma.world.bucket import bucket


@pytest.fixture(scope="module")
def assembly():
    root = ET.fromstring("""
    <mujoco>
      <default><geom mass="0" contype="0" conaffinity="0"/></default>
      <asset><material name="paint"/><material name="steel"/><material name="dark"/></asset>
      <worldbody>
        <body name="bucket">
          <joint name="bucket" axis="0 1 0"/>
          <inertial mass="400" pos="0 0 .4" diaginertia="60 60 60"/>
        </body>
      </worldbody>
    </mujoco>
    """)
    files = {}
    bucket(root.find("asset"), root.find("worldbody/body"), files)
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets=files)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    return model, data


def _vertices(model, data, name):
    geom = model.geom(name)
    mesh = geom.dataid[0]
    start = model.mesh_vertadr[mesh]
    points = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
    pose = data.geom(name)
    return points @ pose.xmat.reshape(3, 3).T + pose.xpos


def test_bare_and_cutting_widths(assembly):
    model, data = assembly
    names = [model.geom(i).name for i in range(model.ngeom)]
    for cutters, half_width in [(False, 0.425), (True, 0.485)]:
        points = np.vstack(
            [
                _vertices(model, data, name)
                for name in names
                if cutters or not name.startswith("bucket_cutter")
            ]
        )
        y = points[:, 1]
        np.testing.assert_allclose([y.min(), y.max()], [-half_width, half_width], atol=1e-6)


def test_sites_on_the_five_cutting_tips(assembly):
    model, data = assembly
    for i, y in enumerate(np.linspace(-0.354, 0.354, 5), 1):
        name = f"bucket_tooth_{i}"
        site = data.site(name).xpos
        np.testing.assert_allclose(site, [0, y, 1.230], atol=1e-8)
        tooth = _vertices(model, data, name)
        edge = tooth[tooth[:, 2] >= tooth[:, 2].max() - 1e-6]
        assert np.ptp(edge[:, 1]) > 0.04
        np.testing.assert_allclose(edge.mean(axis=0), site, atol=1e-6)
    np.testing.assert_allclose(data.site("bucket_tip").xpos, data.site("bucket_tooth_3").xpos)


def _distance(assembly, origin, direction):
    return mj.mj_ray(
        *assembly, np.array(origin, float), np.array(direction, float), None, True, -1, None
    )


def test_open_mouth_and_plate_thickness(assembly):
    for y in (-0.37, -0.2, 0.2, 0.37):
        for z in (0.3, 0.425, 0.65):
            depth = _distance(assembly, (0.1, y, z), (-1, 0, 0))
            assert 0.75 < depth < 0.88
        outside = _distance(assembly, (-1, y, 0.425), (1, 0, 0))
        inside = _distance(assembly, (0, y, 0.425), (-1, 0, 0))
        assert 1 - inside - outside == pytest.approx(0.020, abs=0.0001)
    for sign in (-1, 1):
        inside = _distance(assembly, (-0.4, 0, 0.45), (0, sign, 0))
        outside = _distance(assembly, (-0.4, sign, 0.45), (0, -sign, 0))
        assert inside == pytest.approx(0.400)
        assert 1 - inside - outside == pytest.approx(0.018)


def test_ears_clear_the_link_and_arm_and_leave_both_bores_open(assembly):
    for pin in (np.zeros(2), xz("link_pin")):
        for angle in np.linspace(0.1, 2 * np.pi + 0.1, 16, endpoint=False):
            radial = np.array([np.cos(angle), np.sin(angle)])
            for sign in (-1, 1):
                x, z = pin + 0.035 * radial
                assert _distance(assembly, (x, 0, z), (0, sign, 0)) == -1
                x, z = pin + 0.047 * radial
                seat = _distance(assembly, (x, sign * 0.15, z), (0, -sign, 0))
                assert seat == pytest.approx(0.015, abs=1e-7)
                x, z = pin + 0.053 * radial
                assert _distance(assembly, (x, 0, z), (0, sign, 0)) == pytest.approx(0.096)
