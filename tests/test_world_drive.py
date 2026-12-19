"""Drive the locked inspection mass on an inclined plane in ground coordinates."""

import os
import xml.etree.ElementTree as ET
from functools import cache

import mujoco as mj
import numpy as np
import pytest

from hma.machine.mass import GAUGE, TRACK_CHAINS, full_inertia
from hma.world.balance import locked_mass
from hma.world.drive import FRICTION, RADIUS, SPEED, add_tracks, drive_torques
from hma.world.excavator import POSES, Excavator
from hma.world.physics import _STATE, _Cuda, scene_xml


@cache
def _solid(side):
    rig = Excavator()
    if side:
        assert rig.pose(np.radians((90, *POSES["Reach"][1:])))
    return locked_mass(rig.model, rig.data)


def drive_model(side=False, hz=256, slope=0, step=0):
    """Positive slope in radians rises along X. The step height is in metres."""
    solid = _solid(side)
    root = ET.fromstring(scene_xml("empty"))
    world = root.find("worldbody")
    if step:
        ET.SubElement(world, "geom", type="box", pos="6.5 0 0", size=f"4 12 {step}")
    base = ET.SubElement(world, "body", name="base")
    ET.SubElement(base, "freejoint")
    ET.SubElement(
        base,
        "inertial",
        mass=str(solid.mass - 10),
        pos=" ".join(map(str, solid.com)),
        fullinertia=" ".join(map(str, full_inertia(solid))),
    )
    add_tracks(root, base)
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    model.opt.timestep = 1 / hz
    model.opt.gravity[:] = [-9.81 * np.sin(slope), 0, -9.81 * np.cos(slope)]
    return model


def drive_trace(m, d, left, right, seconds, step=mj.mj_step):
    """Run step(model, data) with fresh controls. Return post-step base pose and velocities."""
    trace = np.empty((round(seconds / m.opt.timestep), 7 + m.nv))
    for row in trace:
        d.ctrl[-10:] = drive_torques(m, d, left, right)
        step(m, d)
        row[:7] = d.qpos[:7]
        row[7:] = d.qvel
    return trace


def _settled(side, hz, slope=0, step=0):
    m = drive_model(side, hz, slope, step)
    d = mj.MjData(m)
    drive_trace(m, d, 0, 0, 0.5)
    return m, d


@pytest.mark.parametrize("side", [False, True])
def test_roller_layout_and_load_transfer(side):
    m, d = _settled(side, 256)
    assert m.body_mass.sum() == pytest.approx(12_000)
    assert m.nv == 16 and m.nu == 10
    for i, side_name in enumerate(("left", "right")):
        for j in range(5):
            name = f"{side_name}_{j}"
            assert m.body(name).mass[0] == 1
            assert m.geom(name).rgba[3] == 0
            assert m.joint(name).dofadr[0] == 6 + 5 * i + j
            np.testing.assert_array_equal(m.joint(name).axis, [0, 1, 0])
            assert m.actuator(name).id == 5 * i + j
            assert m.actuator(name).gear[0] == 1
    assert d.ncon == 10
    normal = d.efc_force[d.contact.efc_address]
    assert normal.sum() == pytest.approx(12_000 * 9.81, rel=1e-4)
    x, y, _ = d.contact.pos.T
    static_x = x @ normal / normal.sum()
    share = normal[y > 0].sum() / normal.sum()
    assert share == pytest.approx(0.5 + d.subtree_com[0, 1] / GAUGE, abs=0.001)
    assert (share > 0.5) == side
    drive_trace(m, d, 1, 1, 1 / 16)
    normal = d.efc_force[d.contact.efc_address]
    assert d.contact.pos[:, 0] @ normal / normal.sum() < static_x - 0.25


@pytest.mark.parametrize("sign", [-1, 1])
def test_drive_brake_and_reversal_limits(sign):
    m = drive_model()
    d = mj.MjData(m)
    stall = drive_torques(m, d, sign * SPEED, None)
    np.testing.assert_allclose(stall[:5], sign * 51_000 * RADIUS / 5)
    np.testing.assert_array_equal(stall[5:], 0)
    d.qvel[-10:] = sign * np.linspace(0.1, 3, 10) / RADIUS
    d.qfrc_constraint[-10:] = sign * 10_000
    for target in (0, -sign * SPEED, sign * SPEED):
        torque = drive_torques(m, d, target, target)
        power = torque * d.qvel[-10:]
        assert np.max(np.abs(torque)) <= 51_000 * RADIUS / 5
        assert np.max(np.abs(power)) <= 45_500 / 10
        if target * sign <= 0:
            assert np.all(power < 0)
    np.testing.assert_array_equal(drive_torques(m, d, 10, -10), drive_torques(m, d, SPEED, -SPEED))
    d.qfrc_constraint[-10:] *= -1
    assert np.all(drive_torques(m, d, 0, 0) * d.qvel[-10:] <= 0)
    with pytest.raises(ValueError):
        drive_torques(m, d, np.nan, None)


@pytest.mark.parametrize("side", [False, True])
@pytest.mark.parametrize("angle", [0, 10])
@pytest.mark.parametrize("sign", [-1, 1])
def test_straight_coast_brake_and_refinement(side, angle, sign):
    slope = np.radians(angle)
    results = []
    for hz in (256, 512):
        m, d = _settled(side, hz, slope)
        drive_trace(m, d, sign, sign, 1)
        speed = d.qvel[0]
        assert speed == pytest.approx(sign, abs=0.06 if angle else 0.002)
        assert abs(d.qvel[5]) < 0.001
        drive_trace(m, d, None, None, 0.25)
        np.testing.assert_array_equal(d.ctrl, 0)
        expected = m.opt.gravity[0] * 12_000 / (12_000 + TRACK_CHAINS)
        assert (d.qvel[0] - speed) * 4 == pytest.approx(expected, abs=0.02)
        before = d.qpos[0]
        drive_trace(m, d, 0, 0, 1.5)
        assert sign * (d.qpos[0] - before) > 0
        assert abs(d.qvel[0]) < (0.012 if angle else 1e-5)
        results.append([speed, before, d.qpos[0]])
    np.testing.assert_allclose(*results, atol=0.005)


@pytest.mark.parametrize("side", [False, True])
@pytest.mark.parametrize("angle", [0, 10])
def test_downhill_slide_against_coulomb(side, angle):
    """Add 1 m/s of downhill slip and measure travel relative to steady brake creep."""
    slope = np.radians(angle)
    decel = 9.81 * (FRICTION * np.cos(slope) - np.sin(slope))
    for hz in (256, 512):
        m, d = _settled(side, hz, slope)
        start = d.qpos[0]
        d.qvel[0] -= 1
        slide = drive_trace(m, d, 0, 0, 0.5)
        measured = 16 * (slide[hz // 8, 7] - slide[hz // 16, 7])
        assert measured == pytest.approx(decel, rel=0.06)
        assert abs(d.qvel[0]) < 0.012
        distance = start - d.qpos[0] + 0.5 * d.qvel[0]
        assert distance == pytest.approx(1 / (2 * decel), abs=0.005)


@pytest.mark.parametrize("side", [False, True])
@pytest.mark.parametrize("offset", [-0.5, 0.5])
def test_sliding_either_side_of_friction_angle(side, offset):
    slope = np.arctan(FRICTION) + np.radians(offset)
    expected = 9.81 * (FRICTION * np.cos(slope) - np.sin(slope))
    for hz in (256, 512):
        m, d = _settled(side, hz, slope)
        d.qvel[0] -= 0.5
        slide = drive_trace(m, d, 0, 0, 1)
        measured = 2 * (slide[-1, 7] - slide[hz // 2 - 1, 7])
        assert measured == pytest.approx(expected, abs=0.04)


@pytest.mark.parametrize("side", [False, True])
@pytest.mark.parametrize("angle", [0, 10])
@pytest.mark.parametrize("sign", [-1, 1])
def test_skid_turn_and_refinement(side, angle, sign):
    results = []
    for hz in (256, 512):
        m, d = _settled(side, hz, np.radians(angle))
        trace = drive_trace(m, d, -sign, sign, 2)
        yaw = sign * trace[-hz // 2 :, 12]
        assert yaw.mean() > 0.02 and yaw.std() < 0.025
        belts = RADIUS * trace[-hz // 2 :, -10:].reshape(-1, 2, 5)
        assert np.max(np.ptp(belts, axis=2)) < 0.01
        no_slip = sign * (belts[:, 1] - belts[:, 0]).mean() / GAUGE
        assert yaw.mean() < 0.8 * no_slip
        results.append([yaw.mean(), 2 * np.arctan2(d.qpos[6], d.qpos[3])])
    np.testing.assert_allclose(*results, atol=0.025)


def _energy(m, d):
    """Align gravity work with midpoint velocities since Euler advances at end velocity."""
    mj.mj_forward(m, d)
    mj.mj_energyPos(m, d)
    mj.mj_energyVel(m, d)
    mj.mj_subtreeVel(m, d)
    gravity_power = m.body_mass.sum() * (m.opt.gravity @ d.subtree_linvel[0])
    return d.energy.sum() + 0.5 * m.opt.timestep * gravity_power


@pytest.mark.parametrize("side", [False, True])
@pytest.mark.parametrize("hz", [256, 512])
@pytest.mark.parametrize("angle", [0, 10])
def test_friction_power_and_energy(side, hz, angle):
    m, d = _settled(side, hz, np.radians(angle))
    work = np.zeros(2)

    def measure(m, d):
        before = d.qvel.copy()
        mj.mj_step(m, d)
        mid = (before + d.qvel) / 2
        power = d.actuator_force * mid[-10:]
        assert np.abs(power).sum() <= 45_500
        work[0] += power.sum() / hz
        work[1] += d.qfrc_constraint @ mid / hz
        forces = d.efc_force[d.contact.efc_address[:, None] + np.arange(3)]
        tangent = np.linalg.norm(forces[:, 1:], axis=1)
        assert np.all(tangent <= FRICTION * forces[:, 0] + 1e-5)

    for left, right in ((-1, -1), (0, 0), (-1, 1)):
        initial = _energy(m, d)
        work[:] = 0
        drive_trace(m, d, left, right, 1, measure)
        assert _energy(m, d) - initial == pytest.approx(work.sum(), abs=3)
        assert work[1] < 0
        absorbing = left == 0 or (angle > 0 and right < 0)
        assert np.sign(work[0]) == (-1 if absorbing else 1)


@pytest.mark.parametrize("side", [False, True])
@pytest.mark.parametrize("height", [0.15, 0.2])
def test_step_outcome(side, height):
    for hz in (256, 512):
        m, d = _settled(side, hz, step=height)
        drive_trace(m, d, 1, 1, 5)
        x, _, z = d.qpos[:3]
        if height == 0.15:
            assert x > 4 and z == pytest.approx(height, abs=0.002)
        else:
            assert 0.7 < x < 0.8 and abs(z) < 0.005


@pytest.mark.skipif(os.environ.get("HMA_TEST_CUDA") != "1", reason="set HMA_TEST_CUDA=1")
@pytest.mark.parametrize("side, angle", [(False, 0), (True, 10)])
@pytest.mark.parametrize("hz", [256, 512])
def test_device_drive_and_turn(side, angle, hz):
    m = drive_model(side, hz, np.radians(angle))
    cuda = _Cuda(m, "cuda:0")

    def run(gpu, turn):
        d = mj.MjData(m)
        if gpu:
            cuda.reset()

        def advance(m, d):
            if gpu:
                mj.mj_setState(m, d, cuda.step(1, d.ctrl), _STATE)
            else:
                mj.mj_step(m, d)
            mj.mj_forward(m, d)

        drive_trace(m, d, 0, 0, 0.5, advance)
        if turn:
            trace = drive_trace(m, d, -1, 1, 2, advance)
            yaw = trace[-hz // 2 :, 12].mean()
            assert yaw > 0.02
            return yaw, d.qpos[0]
        drive_trace(m, d, 1, 1, 1, advance)
        speed = d.qvel[0]
        drive_trace(m, d, None, None, 0.25, advance)
        before = d.qpos[0]
        drive_trace(m, d, 0, 0, 1, advance)
        return speed, d.qpos[0] - before, d.qvel[0]

    for turn in (False, True):
        np.testing.assert_allclose(run(False, turn), run(True, turn), atol=0.025 if turn else 0.005)
