"""The culled machine mask must agree with testing every point against every box."""

import numpy as np
import pytest

from hma.machine.kinematics import SWING_HEIGHT
from hma.world.camera import intrinsics, mount
from hma.world.mapping import TILE
from hma.world.onboard import Onboard, rays

MATRIX = intrinsics()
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


def view(joint):
    c, s = np.cos(joint[0]), np.sin(joint[0])
    swing = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    pose = mount()
    return swing @ pose[:, :3], swing @ pose[:, 3] + [0, 0, SWING_HEIGHT]


def compare(onboard, depth, joint):
    """Mask an image and hold it against testing every return, given the camera's usual place."""
    turn, position = view(joint)
    near, far = np.empty((2, -(-depth.shape[0] // TILE), -(-depth.shape[1] // TILE)))
    for i, j in np.ndindex(near.shape):
        tile = depth[i * TILE : (i + 1) * TILE, j * TILE : (j + 1) * TILE]
        near[i, j] = np.nanmin(tile, initial=65.536)
        far[i, j] = np.nanmax(tile, initial=0)
    machine = onboard._masked(depth, near, far, MATRIX, turn, position, joint)
    seen = np.isfinite(depth)
    points = (rays(MATRIX, depth.shape)[seen] * depth[seen, None]) @ turn.T + position
    np.testing.assert_array_equal(machine[seen], exhaustive(onboard, points, joint))
    assert not machine[~seen].any()
    return machine


def faces(onboard, joint, k, shape=(180, 320)):
    """Distance at which each pixel's ray enters padded box k, NaN where it misses."""
    turn, position = view(joint)
    onboard._rig._place(joint)
    d, i = onboard._rig.data, onboard._boxes[k]
    axes = d.geom_xmat[i].reshape(3, 3)
    ray = rays(MATRIX, shape) @ turn.T @ axes
    eye = (position - d.geom_xpos[i]) @ axes - onboard._middle[k]
    with np.errstate(divide="ignore", invalid="ignore"):
        a, b = (-onboard._half[k] - eye) / ray, (onboard._half[k] - eye) / ray
    enter, leave = np.minimum(a, b).max(axis=-1), np.maximum(a, b).min(axis=-1)
    return np.where((enter < leave) & (enter > 0.3), enter, np.nan)


@pytest.fixture
def asked(monkeypatch):
    calls, inside = [], Onboard._inside

    def counted(self, points, square, k):
        calls.append(k)
        return inside(self, points, square, k)

    monkeypatch.setattr(Onboard, "_inside", counted)
    return calls


@pytest.mark.parametrize("joint", JOINTS)
@pytest.mark.parametrize("shape", [(180, 320), (61, 83)])
def test_the_mask_matches_every_box_for_any_image(onboard, joint, shape):
    rng = np.random.default_rng(5)
    rough = rng.uniform(0.3, 8, shape)
    rough[rng.random(shape) < 0.2] = np.nan
    smooth = np.linspace(1, 5, shape[1]) + rng.normal(0, 0.02, shape)
    assert sum(compare(onboard, depth, joint).sum() for depth in (rough, smooth)) > 0
    assert not compare(onboard, np.full(shape, np.nan), joint).any()


@pytest.mark.parametrize("gap", [0, 1e-15, -1e-15, 1e-9, -1e-9, 1e-7, -1e-7, 1e-3, -1e-3])
def test_returns_on_a_face_get_the_exhaustive_verdict(onboard, asked, gap):
    met = 0
    for joint in JOINTS:
        for k in range(0, len(onboard._boxes), 6):
            depth = faces(onboard, joint, k) + gap
            if np.isfinite(depth).any():
                asked.clear()
                compare(onboard, depth, joint)
                met += k in asked
    assert (met > 0) == (abs(gap) <= 1e-9)


def test_box_frames_are_rotations_and_every_box_has_width(onboard):
    for joint in JOINTS:
        onboard._rig._place(joint)
        axes = onboard._rig.data.geom_xmat[onboard._boxes].reshape(-1, 3, 3)
        assert np.abs(axes.transpose(0, 2, 1) @ axes - np.eye(3)).max() < 1e-12
        assert np.abs(onboard._rig.data.geom_xpos[onboard._boxes]).max() < 15
    assert onboard._margin.min() >= 0.06
