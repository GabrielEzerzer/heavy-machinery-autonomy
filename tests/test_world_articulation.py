"""Force, work and ground reactions on the free machine, in SI units."""

import os

import mujoco as mj
import numpy as np
import pytest

from hma.machine import JOINT_NAMES, cylinders, mass
from hma.world.articulation import _bounded_torques, articulated_model, joint_torques, sync
from hma.world.balance import locked_mass
from hma.world.drive import drive_torques
from hma.world.excavator import POSES, Excavator
from hma.world.physics import _STATE, _Cuda
from hma.world.support import reactions


@pytest.fixture(scope="module")
def machine():
    return articulated_model()


def _ready(model):
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, 0)
    mj.mj_forward(model, data)
    return data


def test_free_ready_matches_locked_inertia_and_visible_parts(machine):
    m, d = machine, _ready(machine)
    assert (m.nq, m.nv, m.nu, m.neq) == (11, 10, 4, 0)
    assert m.joint("base").type[0] == mj.mjtJoint.mjJNT_FREE
    assert tuple(m.joint(i).name for i in m.actuator_trnid[:, 0]) == JOINT_NAMES
    np.testing.assert_array_equal(m.actuator_gear[:, 0], 1)
    rig = Excavator()
    locked = locked_mass(rig.model, rig.data)
    solids = []
    for i in np.flatnonzero(m.body_mass):
        axes = d.ximat[i].reshape(3, 3)
        inertia = axes @ np.diag(m.body_inertia[i]) @ axes.T
        solids.append(mass.Solid(m.body_mass[i], d.xipos[i], inertia))
    free = mass.combine(solids)
    assert free.mass == pytest.approx(12_000)
    np.testing.assert_allclose(free.com, locked.com, atol=1e-10)
    np.testing.assert_allclose(free.inertia, locked.inertia, atol=1e-6)
    visible = m.geom_group == 0
    before = rig.model.geom_group == 0
    np.testing.assert_array_equal(m.geom_dataid[visible], rig.model.geom_dataid[before])
    np.testing.assert_allclose(d.geom_xpos[visible], rig.data.geom_xpos[before], atol=1e-10)
    np.testing.assert_allclose(d.geom_xmat[visible], rig.data.geom_xmat[before], atol=1e-10)


def test_swing_motor_reacts_against_airborne_base(machine):
    m, d = machine, _ready(machine)
    d.qpos[2] = 1
    mj.mj_forward(m, d)
    d.ctrl[:] = joint_torques(m, d, np.radians([20, *POSES["Ready"][1:]]))
    mj.mj_step(m, d)
    mj.mj_forward(m, d)
    mj.mj_subtreeVel(m, d)
    assert d.ncon == 0 and d.qvel[5] < 0 < d.qvel[6]
    np.testing.assert_allclose(d.subtree_linvel[0], m.opt.gravity * m.opt.timestep, atol=1e-5)
    np.testing.assert_allclose(d.subtree_angmom[0], 0, atol=0.05)


def test_linkage_follows_translated_and_tilted_base(machine):
    d = _ready(machine)
    d.qpos[:3] = [2, -1, 0.3]
    d.qpos[3:7] = [0.8, 0.6, 0, 0]
    d.qpos[7:] = np.radians([30, -40, 100, 54])
    sync(machine, d)
    for pin, (name, local) in cylinders.PINS.items():
        parent = d.body(name)
        anchor = parent.xpos + parent.xmat.reshape(3, 3) @ local
        if pin == "link_pin":
            pin = "bucket_link"
        elif pin.endswith(("_foot", "_head")):
            pin = pin.split("_")[0] + "_barrel"
        np.testing.assert_allclose(d.body(pin).xpos, anchor, atol=1e-9)
    for link, length in (("side_link", cylinders.SIDE_LINK), ("bucket_link", cylinders.H_LINK)):
        body = d.body(link)
        end = body.xpos + length * body.xmat.reshape(3, 3)[:, 0]
        np.testing.assert_allclose(end, d.body("bucket_rod").xpos, atol=1e-9)


@pytest.mark.parametrize("direction", [1, -1])
def test_relief_work_over_full_stroke(machine, direction):
    d = _ready(machine)
    path = np.linspace(*machine.jnt_range[2:].T, 129)
    lengths = []
    for q in (path[0], path[-1]):
        d.qpos[8:11] = q
        sync(machine, d)
        lengths.append(
            [
                np.linalg.norm(d.body(j + "_rod").xpos - d.body(j + "_barrel").xpos)
                for j in cylinders.CYLINDER_JOINTS
            ]
        )
    area = np.array([0.105, 0.115, 0.100]) ** 2
    if direction < 0:
        area -= np.array([0.070, 0.080, 0.070]) ** 2
    force = direction * 34.3e6 * np.pi / 4 * area * [2, 1, 1]
    demand = direction * 1e9 * np.array([1, -1, 1, 1])
    torques = [_bounded_torques(np.r_[0, q], demand) for q in (path[1:] + path[:-1]) / 2]
    torques = np.array(torques)
    np.testing.assert_array_equal(torques[:, 0], direction * 34_000)
    work = np.sum(torques[:, 1:] * np.diff(path, axis=0), axis=0)
    travel = np.array(lengths[1]) - lengths[0]
    np.testing.assert_allclose(work, force * travel, rtol=2e-5)


def _energy(m, d):
    mj.mj_energyPos(m, d)
    mj.mj_energyVel(m, d)
    return d.energy.sum()


def _move(m, d, angles, seconds):
    target = np.radians(angles)
    dt = m.opt.timestep
    energy = _energy(m, d)
    work = drag = ground = 0
    loads, power = [], []
    for _ in range(round(seconds / dt)):
        d.ctrl[:] = joint_torques(m, d, target)
        start = d.qvel.copy()
        mj.mj_step(m, d)
        delta = (start + d.qvel) * (dt / 2)
        work += d.qfrc_actuator @ delta
        drag += d.qfrc_passive @ delta
        ground += d.qfrc_constraint @ delta
        loads.append(reactions(m, d))
        power.append(d.qfrc_actuator[6] * delta[6] / dt)
        mj.mj_forward(m, d)
    change = _energy(m, d) - energy
    assert change == pytest.approx(work + drag + ground, abs=1)
    np.testing.assert_allclose(d.qpos[7:], target, atol=1e-5)
    np.testing.assert_allclose(d.qvel, 0, atol=2e-5)
    weight = m.body_mass.sum() * 9.81
    loads = np.array(loads)
    assert np.mean(loads.sum(axis=1)) == pytest.approx(weight, abs=1)
    assert loads[-1].sum() == pytest.approx(weight, abs=1)
    return work, drag, loads, np.array(power)


@pytest.mark.parametrize("payload", [0, 600])
def test_raise_hold_brake_and_lower(machine, payload):
    m = articulated_model(payload)
    assert m.body_mass.sum() == pytest.approx(12_000 + payload)
    empty = _ready(machine)
    bucket = empty.body("bucket")
    centre = bucket.xpos + bucket.xmat.reshape(3, 3) @ [-0.4, 0, 0.55]
    expected = (12_000 * empty.subtree_com[0] + payload * centre) / (12_000 + payload)
    np.testing.assert_allclose(_ready(m).subtree_com[0], expected, atol=1e-9)
    raised = (0, -45, 95, 60)
    results = []
    for hz in (256, 512):
        m.opt.timestep = 1 / hz
        d = _ready(m)
        _move(m, d, POSES["Ready"], 1)
        up, loss, loads, _ = _move(m, d, raised, 2.5)
        assert up > 10_000 and loss < 0
        assert loads.min() > 0 and np.ptp(loads.sum(axis=1)) > 5_000
        hold, _, _, _ = _move(m, d, raised, 1)
        assert abs(hold) < 0.1
        for name in cylinders.CYLINDER_JOINTS:
            joint, body = m.joint(name), m.body(name)
            arm = d.subtree_com[body.id] - d.xanchor[joint.id]
            gravity = body.subtreemass[0] * np.array([0, 0, -9.81])
            moment = np.cross(arm, gravity) @ d.xaxis[joint.id]
            assert d.actuator(name).force[0] == pytest.approx(-moment, abs=1)
        _, _, loads, power = _move(m, d, (20, *raised[1:]), 3)
        assert power.max() > 1_000 and power.min() < -1_000
        assert power.argmax() < power.argmin()
        assert loads.min() > 0 and np.ptp(loads[:, 0] - loads[:, 1]) > 1_000
        down, loss, loads, _ = _move(m, d, (20, *POSES["Ready"][1:]), 2.5)
        assert down < -10_000 and loss < 0
        assert loads.min() > 0 and np.ptp(loads.sum(axis=1)) > 5_000
        results.append([up, down, *loads[-1]])
    np.testing.assert_allclose(*results, atol=1)


def test_lower_onto_bevel_unloads_soles(machine):
    m, d = machine, _ready(machine)
    target = np.radians([0, -26, 105, 47])
    for _ in range(512):
        d.ctrl[:] = joint_torques(m, d, target)
        mj.mj_step(m, d)
        mj.mj_forward(m, d)
    names = {m.geom(j).name for _, j in d.contact.geom}
    assert {f"bucket_tooth_{i}" for i in range(1, 6)} <= names
    assert d.site("bucket_tip").xpos[2] > 0.02
    assert min(d.contact.dist) > -0.001
    assert sum(reactions(m, d)) < 12_000 * 9.81 - 1_000
    assert np.linalg.norm(d.qpos[7:] - target) > 0.05


def test_depth_pose_intersects_ground_with_boom_and_arm(machine):
    d = _ready(machine)
    d.qpos[7:] = np.radians(POSES["Depth"])
    sync(machine, d)
    assert {"boom", "arm"} <= {machine.geom(j).name for _, j in d.contact.geom}


@pytest.mark.skipif(os.environ.get("HMA_TEST_CUDA") != "1", reason="set HMA_TEST_CUDA=1")
def test_loaded_teeth_and_rollers_fit_on_device():
    m = articulated_model(600, tracks=True)
    target = np.radians([0, -26, 105, 47])
    histories = []
    for gpu in (None, _Cuda(m, "cuda:0")):
        d = _ready(m)
        if gpu is not None:
            gpu.reset()
        heights = []
        constraints = []
        for _ in range(768):
            d.ctrl[:4] = joint_torques(m, d, target)
            d.ctrl[4:] = drive_torques(m, d, 0, 0)
            if gpu is None:
                mj.mj_step(m, d)
            else:
                mj.mj_setState(m, d, gpu.step(1, d.ctrl), _STATE)
            sync(m, d)
            constraints.append(d.nefc)
            heights.append(d.site("bucket_tip").xpos[2])
        assert max(constraints) > 64
        assert 0.02 < heights[-1] < 0.03
        assert any(m.geom(j).name.startswith("bucket_tooth") for j in d.contact.geom.flat)
        histories.append(heights)
    np.testing.assert_allclose(*histories, atol=0.001)
