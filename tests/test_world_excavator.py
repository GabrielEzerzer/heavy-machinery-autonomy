"""Integrated checks of the static inspection rig against the drawing and joint geometry."""

import xml.etree.ElementTree as ET

import glfw
import mujoco as mj
import numpy as np
import pytest

from hma.machine.kinematics import forward_kinematics
from hma.world.excavator import POSES, Excavator, inspector_xml
from hma.world.viewer import _Inspector


@pytest.fixture(scope="module")
def machine():
    return Excavator()


def test_editing_one_machine_leaves_the_next_unchanged():
    root, files = inspector_xml()
    before, meshes = ET.tostring(root), dict(files)
    root.find("worldbody/body").clear()
    files.clear()
    root, files = inspector_xml()
    assert ET.tostring(root) == before and files == meshes


def test_reference_poses(machine):
    m, d = machine.model, machine.data
    assert m.nq == m.njnt == 4 and m.nmocap == 8
    assert not np.any(m.geom_contype | m.geom_conaffinity)
    for name, angles in POSES.items():
        assert machine.pose(np.radians(angles))
        tip = d.site("bucket_tip").xpos
        np.testing.assert_allclose(tip, forward_kinematics(d.qpos)[0], atol=1e-8)
        np.testing.assert_allclose(tip, d.site("bucket_tooth_3").xpos)
        radius = np.linalg.norm(tip[:2])
        assert machine.below_grade == (name == "Depth")
        if name == "Reach":
            assert radius == pytest.approx(8.2691, abs=1e-4)
        if name == "Grade":
            gap = mj.mj_geomDistance(
                m, d, m.geom("bucket_tooth_3").id, m.geom("ground").id, 0.1, None
            )
            assert gap == pytest.approx(0, abs=1e-6)
            assert radius == pytest.approx(8.1451, abs=1e-4)
        if name == "High":
            assert tip[2] == pytest.approx(8.5420, abs=1e-4)
        if name == "Dump":
            wrist = d.body("bucket").xpos
            np.testing.assert_allclose(wrist - tip, [0, 0, 1.23], atol=1e-8)
            assert wrist[2] == pytest.approx(7.3658, abs=1e-4)
            assert tip[2] == pytest.approx(6.1358, abs=1e-4)
        if name == "Depth":
            assert tip[2] == pytest.approx(-5.5204, abs=1e-4)


def test_turn_and_joint_sweeps(machine):
    d = machine.data
    machine.reset()
    track = d.geom("left_shoes").xpos.copy()
    for i, stops in enumerate([(-180, 180), (-70, 44), (30, 152), (-33, 143)]):
        q = np.radians(POSES["Ready"])
        for angle in np.linspace(*stops, 21):
            q[i] = np.radians(angle)
            assert machine.pose(q)
            np.testing.assert_array_equal(track, d.geom("left_shoes").xpos)
            np.testing.assert_allclose(
                d.site("bucket_tip").xpos, forward_kinematics(q)[0], atol=1e-8
            )
            np.testing.assert_allclose(d.geom("wrist_pin").xpos, d.body("bucket").xpos, atol=1e-8)
            np.testing.assert_allclose(
                d.geom("link_pin").xpos, d.body("bucket_link").xpos, atol=1e-8
            )


def test_clearance_rejection_preserves_the_complete_pose(machine):
    machine.reset()
    d = machine.data
    arrays = (d.qpos, d.xpos, d.geom_xpos, d.geom_xmat, d.mocap_pos, d.mocap_quat, d.site_xpos)
    before = [a.copy() for a in arrays]
    for angles in [(45, 44, 30, -33), (45, -13, 152, 25), (0, -70, 152, 54)]:
        assert not machine.pose(np.radians(angles))
    for angles in [(0, 45, 70, 80), (np.nan, 0, 50, 0), (0, 0, 42), (0, 0, 30, -34)]:
        with pytest.raises(ValueError):
            machine.pose(np.radians(angles))
    for a, b in zip(arrays, before, strict=True):
        np.testing.assert_array_equal(a, b)


def test_inspection_controls(machine):
    view = _Inspector(machine)
    for i, key in enumerate((glfw.KEY_Q, glfw.KEY_W, glfw.KEY_E, glfw.KEY_T)):
        old = machine.data.qpos.copy()
        view.key(None, key, 0, glfw.REPEAT, 0)
        np.testing.assert_allclose(np.degrees(machine.data.qpos - old), np.eye(4)[i])
    view.command(glfw.KEY_5)
    assert not view.options.geomgroup[2] and view.options.geomgroup[4]
    view.command(glfw.KEY_W)
    assert np.degrees(machine.data.qpos[1]) == pytest.approx(44)
    view.command(glfw.KEY_R)
    assert view.options.geomgroup[2] and not view.options.geomgroup[4]
    np.testing.assert_allclose(np.degrees(machine.data.qpos), POSES["Ready"])
    view.command(glfw.KEY_SPACE)
    assert not view.playing and machine.data.time == 0
