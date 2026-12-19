import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from hma.machine.cylinders import H_LINK, PINS, SIDE_LINK, cylinder_length
from hma.machine.model import MACHINE_XML
from hma.world.linkage import linkage, sync_linkage


@pytest.fixture(scope="module")
def model():
    root = ET.parse(MACHINE_XML).getroot()
    asset, world = root.find("asset"), root.find("worldbody")
    for mesh in asset.findall("mesh"):
        asset.remove(mesh)
    ET.SubElement(asset, "material", name="dark")
    ET.SubElement(ET.SubElement(root, "default"), "geom", mass="0", contype="0", conaffinity="0")
    for body in world.iter("body"):
        for geom in body.findall("geom"):
            body.remove(geom)
        if body.get("name") == "base":
            body.remove(body.find("freejoint"))
        else:
            ET.SubElement(body, "inertial", pos="0 0 0", mass="1", diaginertia="1 1 1")
    files = {}
    linkage(asset, world, files)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets=files)


def test_linkage_is_visual_only(model):
    assert model.nq == model.nv == model.njnt == 4
    assert model.body_mass.sum() == 4
    assert not np.any(model.geom_contype | model.geom_conaffinity)
    assert not np.any(model.body_inertia[model.body_mocapid >= 0])


def test_pin_seating_and_link_closure(model):
    data = mujoco.MjData(model)
    for pose in np.linspace(model.jnt_range[:, 0], model.jnt_range[:, 1], 17):
        data.qpos[:] = pose
        data.qpos[0] = 2 * pose[3]
        mujoco.mj_forward(model, data)
        sync_linkage(model, data)
        mujoco.mj_forward(model, data)
        axis = data.body("upper").xmat.reshape(3, 3)[:, 1]
        centers = {
            "boom_root": data.body("boom").xpos,
            "elbow": data.body("arm").xpos,
            "wrist": data.body("bucket").xpos,
        }
        for name, (body, local) in PINS.items():
            frame = data.body(body)
            centers[name] = frame.xpos + frame.xmat.reshape(3, 3) @ local
        centers["link"] = centers.pop("link_pin")
        foot = centers.pop("boom_foot")
        centers["boom_foot_left"] = foot + 0.273885 * axis
        centers["boom_foot_right"] = foot - 0.273885 * axis
        for name, center in centers.items():
            pin = data.geom(name + "_pin")
            np.testing.assert_allclose(pin.xpos, center, atol=0.00001)
            assert abs(pin.xmat.reshape(3, 3)[:, 2] @ axis) == pytest.approx(1)
            for side, sign in (("left", 1), ("right", -1)):
                cap = data.geom(f"{name}_{side}_cap")
                seat = sign * (cap.xpos - center) @ axis
                assert 0 < seat < model.geom(pin.id).size[1]
        for body, pin, length in (
            ("side_link", "side_link_pin", SIDE_LINK),
            ("bucket_link", "link_pin", H_LINK),
        ):
            start = data.geom(pin).xpos
            end = start + length * data.body(body).xmat.reshape(3, 3)[:, 0]
            np.testing.assert_allclose(end, data.geom("coupler_pin").xpos, atol=1e-10)


@pytest.mark.parametrize(
    "tag, diameter, offset, stroke_mm",
    [
        ("boom_left", 0.070, 0.273885, 952.889),
        ("boom_right", 0.070, -0.273885, 952.889),
        ("arm", 0.080, 0, 1158.881),
        ("bucket", 0.070, 0, 855.025),
    ],
)
def test_cylinder_travel(model, tag, diameter, offset, stroke_mm):
    joint = tag.split("_")[0]
    angles = np.linspace(*model.joint(joint).range, 10001)
    lengths, slopes = cylinder_length(joint, angles)
    assert np.all(slopes > 0) or np.all(slopes < 0)
    assert np.ptp(lengths) * 1000 == pytest.approx(stroke_mm, abs=0.001)
    data = mujoco.MjData(model)
    shaft = model.geom(tag + "_shaft")
    assert 2 * shaft.size[0] == pytest.approx(diameter)
    for i in (0, 5000, 10000):
        data.qpos[:] = [1.1, -0.4, 1.8, 0.3]
        data.joint(joint).qpos[0] = angles[i]
        mujoco.mj_forward(model, data)
        sync_linkage(model, data)
        mujoco.mj_forward(model, data)
        barrel = data.body(joint + "_barrel")
        _, y, axis = barrel.xmat.reshape(3, 3).T
        foot = barrel.xpos + y * offset
        end = data.body(joint + "_rod").xpos + y * offset
        np.testing.assert_allclose(end, foot + lengths[i] * axis, atol=1e-9)
        spans = {}
        for part in ("shaft", "seal", "neck"):
            name = tag + "_" + part
            geom = data.geom(name)
            assert abs(geom.xmat.reshape(3, 3)[:, 2] @ axis) == pytest.approx(1)
            center = (geom.xpos - foot) @ axis
            np.testing.assert_allclose(geom.xpos, foot + center * axis, atol=1e-10)
            half = model.geom(name).size[1]
            spans[part] = center - half, center + half
        mouth = spans["seal"][1]
        assert 0.205 < spans["shaft"][0] < mouth - 0.060
        assert mouth < spans["neck"][0] < spans["shaft"][1] < lengths[i]
