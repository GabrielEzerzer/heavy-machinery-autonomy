"""ZX120 dimensions and component counts from KA-EN200ID, printed pages 4–6."""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from hma.world.foundation import foundation


@pytest.fixture(scope="module")
def model():
    root = ET.fromstring("""
    <mujoco>
      <default><geom mass="0" contype="0" conaffinity="0"/></default>
      <asset/>
      <worldbody>
        <body name="base">
          <body name="upper" pos="0 0 1">
            <joint name="swing" axis="0 0 1"/>
            <inertial mass="1" pos="0 0 0" diaginertia="1 1 1"/>
          </body>
        </body>
      </worldbody>
    </mujoco>
    """)
    asset = root.find("asset")
    for name in ("paint", "steel", "track", "glass", "dark"):
        ET.SubElement(asset, "material", name=name)
    base = root.find("worldbody/body")
    files = {}
    foundation(asset, base, base.find("body"), files)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets=files)


def _vertices(model, swing=0):
    data = mujoco.MjData(model)
    data.qpos[0] = swing
    mujoco.mj_forward(model, data)
    result = {}
    for i in range(model.ngeom):
        if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.mesh(model.geom_dataid[i])
            start = mesh.vertadr[0]
            local = model.mesh_vert[start : start + mesh.vertnum[0]]
            world = local @ data.geom_xmat[i].reshape(3, 3).T + data.geom_xpos[i]
            result[model.geom(i).name] = world * 1000
    return result


def _shoe_count(mesh, faces):
    start = mesh.faceadr[0]
    adjacent = [set() for _ in range(mesh.vertnum[0])]
    for a, b, c in faces[start : start + mesh.facenum[0]]:
        adjacent[a].update((b, c))
        adjacent[b].update((a, c))
        adjacent[c].update((a, b))
    unseen = set(range(len(adjacent)))
    count = 0
    while unseen:
        count += 1
        pending = [unseen.pop()]
        while pending:
            neighbours = adjacent[pending.pop()] & unseen
            pending.extend(neighbours)
            unseen.difference_update(neighbours)
    return count


def test_undercarriage(model):
    vertices = _vertices(model)
    tracks = []
    for side, centre in (("left", 995), ("right", -995)):
        shoes = vertices[f"{side}_shoes"]
        tracks.extend(v for k, v in vertices.items() if k.startswith(f"{side}_"))
        bottom = shoes[np.abs(shoes[:, 2]) < 0.01]
        np.testing.assert_allclose(
            [bottom[:, 1].min(), bottom[:, 1].max()], [centre - 250, centre + 250], atol=0.01
        )
        assert _shoe_count(model.mesh(f"{side}_shoes"), model.mesh_face) == 44
        assert len(np.unique(bottom[:, 0].round(1))) == 16 * 3 * 2
        assert sum(k.startswith(f"{side}_roller_") for k in vertices) == 7
        assert sum(k.startswith(f"{side}_carrier") for k in vertices) == 1
        for wheel, centre_x in (("sprocket", -1440), ("idler", 1440)):
            x = vertices[f"{side}_{wheel}"][:, 0]
            assert (x.max() + x.min()) / 2 == pytest.approx(centre_x, abs=0.01)
    tracks = np.concatenate(tracks)
    np.testing.assert_allclose(np.ptp(tracks, axis=0), [3580, 2490, 790], atol=0.01)
    assert tracks[:, 2].min() == pytest.approx(0, abs=0.01)
    chassis = vertices["chassis"]
    assert chassis[np.abs(chassis[:, 1]) < 500, 2].min() == pytest.approx(440, abs=0.01)


def test_upper_envelope(model):
    vertices = _vertices(model)
    upper = np.concatenate(
        [v for k, v in vertices.items() if model.geom(k).bodyid[0] == model.body("upper").id]
    )
    shell = np.concatenate([vertices[k] for k in ("engine", "cab", "deck", "counterweight")])
    assert np.ptp(shell[:, 1]) == pytest.approx(2460, abs=0.01)
    assert np.ptp(upper[:, 1]) == pytest.approx(2500, abs=0.01)
    assert vertices["cab"][:, 2].max() == pytest.approx(2740, abs=0.01)
    assert upper[:, 2].max() == pytest.approx(2740, abs=0.01)
    rear = upper[upper[:, 0] < 0]
    assert rear[:, 0].min() == pytest.approx(-2130, abs=0.01)
    assert np.linalg.norm(rear[:, :2], axis=1).max() == pytest.approx(2130, abs=0.01)
    assert vertices["counterweight"][:, 2].min() == pytest.approx(890, abs=0.01)


def test_only_the_house_swings(model):
    assert model.njnt == 1 and not model.geom_contype.any() and not model.geom_conaffinity.any()
    np.testing.assert_array_equal(model.body_mass, [0, 0, 1])
    home, turned = _vertices(model), _vertices(model, np.pi / 2)
    for name in ("chassis", "left_shoes", "right_shoes"):
        np.testing.assert_array_equal(home[name], turned[name])
    for name in ("cab", "cab_glass", "engine", "counterweight", "deck", "boom_brackets"):
        x, y, z = home[name].T
        np.testing.assert_allclose(turned[name], np.column_stack((-y, x, z)), atol=0.01)
    bearing = model.geom("slew_bearing")
    assert bearing.bodyid[0] == model.body("base").id
    assert 0.79 < bearing.pos[2] < 0.89
