"""Cylinder geometry against its own derivative, and forces against the ZX120 spec sheet."""

import math

import numpy as np
import pytest

from hma.machine.cylinders import (
    BUCKET_PIVOT,
    CYLINDER_JOINTS,
    H_LINK,
    MAIN_RELIEF,
    PINS,
    SIDE_LINK,
    areas,
    coupler,
    cylinder_length,
    pin_on_child,
    xz,
)
from hma.machine.kinematics import ARM_LENGTH, BUCKET_LENGTH, JOINT_LIMITS


def sweep(joint, n=2001):
    return np.linspace(*JOINT_LIMITS[joint], n)


@pytest.mark.parametrize("joint", CYLINDER_JOINTS)
def test_lever_arm_is_the_derivative_of_cylinder_length(joint):
    q = sweep(joint)
    h = 1e-6
    numeric = (cylinder_length(joint, q + h)[0] - cylinder_length(joint, q - h)[0]) / (2 * h)
    np.testing.assert_allclose(cylinder_length(joint, q)[1], numeric, atol=1e-7)


@pytest.mark.parametrize("joint", CYLINDER_JOINTS)
def test_stroke_over_the_joint_range_fits_one_cylinder(joint):
    length, _ = cylinder_length(joint, sweep(joint))
    stroke = np.ptp(length)
    assert 0.5 < stroke < 1.3
    assert length.min() - stroke > 0.3


@pytest.mark.parametrize("joint", CYLINDER_JOINTS)
def test_lever_arm_keeps_one_sign_and_never_nears_zero(joint):
    _, lever = cylinder_length(joint, sweep(joint))
    assert np.all(np.sign(lever) == np.sign(lever[0]))
    assert np.abs(lever).min() > 0.08


def test_bucket_linkage_stays_away_from_dead_centre():
    q = sweep("bucket")
    c, _ = coupler(q)
    side = np.array(PINS["side_link"][1])[[0, 2]].reshape(2, 1)
    np.testing.assert_allclose(np.hypot(*(c - side)), SIDE_LINK, atol=1e-9)
    a, _ = pin_on_child(BUCKET_PIVOT, q, xz("link_pin"))
    np.testing.assert_allclose(np.hypot(*(c - a)), H_LINK, atol=1e-9)
    u, v = side - c, a - c
    angle = np.degrees(np.arccos((u * v).sum(0) / (np.hypot(*u) * np.hypot(*v))))
    assert 20 < angle.min() and angle.max() < 160


HAND = {"boom": (2, 0.105, 0.070), "arm": (1, 0.115, 0.080), "bucket": (1, 0.100, 0.070)}


@pytest.mark.parametrize("joint", CYLINDER_JOINTS)
def test_piston_areas_match_a_hand_calculation(joint):
    count, bore, rod = HAND[joint]
    head = count * math.pi / 4 * bore**2
    annulus = count * math.pi / 4 * (bore**2 - rod**2)
    assert areas(joint) == pytest.approx((head, annulus))


def test_digging_forces_match_the_spec_sheet():
    q = sweep("bucket")
    curl = MAIN_RELIEF * areas("bucket")[0] * cylinder_length("bucket", q)[1]
    bucket = q[np.argmax(curl)]
    arm_to_tip = math.sqrt(ARM_LENGTH**2 + BUCKET_LENGTH**2
                           + 2 * ARM_LENGTH * BUCKET_LENGTH * math.cos(bucket))
    crowd = MAIN_RELIEF * areas("arm")[0] * cylinder_length("arm", sweep("arm"))[1]
    assert curl.max() / BUCKET_LENGTH == pytest.approx(86e3, rel=0.03)
    assert crowd.max() / arm_to_tip == pytest.approx(65e3, rel=0.03)
