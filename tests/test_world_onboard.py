"""The culled machine mask must agree with testing every point against every box."""

import numpy as np
import pytest

from hma.world import onboard as module
from hma.world.onboard import FAR_M, RUN, SLACK_M, Onboard

JOINTS = np.radians([[0, 40, -100, -40], [0, -35, 105, 47], [70, 44, 46, 0], [-160, -70, 30, 130]])


@pytest.fixture(scope="module")
def onboard():
    return Onboard()


def test_geometry_matches_the_posed_bucket_and_mask(onboard):
    model, data, boxes, points = onboard.geometry(JOINTS[1])
    bucket = data.body("bucket")
    expected = points @ bucket.xmat.reshape(3, 3).T + bucket.xpos
    np.testing.assert_allclose(onboard.bucket(JOINTS[1]), expected)
    np.testing.assert_array_equal(boxes, onboard._boxes)
    assert model.ngeom > boxes.max()


def exhaustive(onboard, points, joint):
    onboard._rig._place(joint)
    d, m = onboard._rig.data, onboard._rig.model
    mask = np.zeros(len(points), bool)
    square = np.einsum("ij,ij->i", points, points)
    for i, margin in zip(onboard._boxes, onboard._margin, strict=True):
        axes = d.geom_xmat[i].reshape(3, 3)
        half = m.geom_aabb[i, 3:] + margin
        centre = d.geom_xpos[i] + axes @ m.geom_aabb[i, :3]
        near = np.flatnonzero(square - 2 * points @ centre < half @ half - centre @ centre)
        if not len(near):
            continue
        inside = (np.abs((points[near] - centre) @ axes) < half).all(axis=1)
        mask[near[inside]] = True
    return mask


def shells(onboard, joint, gap):
    """Corner, edge and face points of every padded box, moved outwards by a gap."""
    onboard._rig._place(joint)
    d, m = onboard._rig.data, onboard._rig.model
    signs = np.stack(np.meshgrid(*[[-1, 0, 1]] * 3), axis=-1).reshape(-1, 3)
    cloud = []
    for i, margin in zip(onboard._boxes, onboard._margin, strict=True):
        axes = d.geom_xmat[i].reshape(3, 3)
        reach = m.geom_aabb[i, 3:] + margin + gap
        cloud.append(d.geom_xpos[i] + (m.geom_aabb[i, :3] + signs * reach) @ axes.T)
    return np.concatenate(cloud)


@pytest.mark.parametrize("joint", JOINTS)
def test_the_mask_matches_every_box_for_any_cloud_length(onboard, joint):
    rng = np.random.default_rng(5)
    steps = rng.normal(0, 0.02, (40 * RUN, 3)).cumsum(axis=0)
    cloud = np.concatenate([steps + [3, 0, 1], rng.uniform([-3, -3, -1], [8, 3, 5], steps.shape)])
    expected = exhaustive(onboard, cloud, joint)
    assert 0 < expected.sum() < len(cloud)
    for count in (0, 1, RUN - 1, RUN, RUN + 1, len(cloud) - 1, len(cloud)):
        np.testing.assert_array_equal(
            onboard._masked(cloud[:count], joint), exhaustive(onboard, cloud[:count], joint)
        )


@pytest.mark.parametrize("gap", [0, 1e-15, -1e-15, SLACK_M, -SLACK_M, 1e-7, -1e-7])
def test_points_touching_a_box_get_the_exhaustive_verdict(onboard, gap):
    for joint in JOINTS:
        cloud = shells(onboard, joint, gap)
        np.testing.assert_array_equal(
            onboard._masked(cloud, joint), exhaustive(onboard, cloud, joint)
        )


def test_only_points_on_a_face_or_out_of_range_need_the_exhaustive_test(onboard, monkeypatch):
    asked, inside = [], Onboard._inside

    def counted(self, points, square, k):
        asked.append(k)
        return inside(self, points, square, k)

    monkeypatch.setattr(module.Onboard, "_inside", counted)
    joint = JOINTS[0]
    onboard._masked(shells(onboard, joint, 0), joint)
    assert len(asked) == len(onboard._boxes)
    asked.clear()
    onboard._masked(np.array([[5.0, 0.0, 10.0], [6.0, 0.0, 10.0]]), joint)
    assert not asked
    for value in (np.nan, np.inf, 2 * FAR_M):
        cloud = np.concatenate([shells(onboard, joint, -0.01), [[value, 0.0, 0.0]]])
        asked.clear()
        with np.errstate(invalid="ignore"):
            np.testing.assert_array_equal(
                onboard._masked(cloud, joint), exhaustive(onboard, cloud, joint)
            )
        assert len(asked) == len(onboard._boxes)


def test_box_frames_are_rotations_and_every_box_has_width(onboard):
    for joint in JOINTS:
        onboard._rig._place(joint)
        axes = onboard._rig.data.geom_xmat[onboard._boxes].reshape(-1, 3, 3)
        assert np.abs(axes.transpose(0, 2, 1) @ axes - np.eye(3)).max() < 1e-12
        assert np.abs(onboard._rig.data.geom_xpos[onboard._boxes]).max() < 15
    assert onboard._margin.min() >= 0.06


@pytest.mark.parametrize("kind", ["<f4", ">f8", "<i8"])
def test_other_number_types_always_get_the_exhaustive_test(onboard, monkeypatch, kind):
    asked, inside = [], Onboard._inside

    def counted(self, points, square, k):
        asked.append(k)
        return inside(self, points, square, k)

    monkeypatch.setattr(module.Onboard, "_inside", counted)
    cloud = shells(onboard, JOINTS[0], 0).astype(kind)
    np.testing.assert_array_equal(
        onboard._masked(cloud, JOINTS[0]), exhaustive(onboard, cloud, JOINTS[0])
    )
    assert len(asked) == len(onboard._boxes)
