"""Pressure work, swept volumes and actuator torques on the tracked machine."""

import mujoco as mj
import numpy as np
import pytest

from hma.world.articulation import articulated_model, sync
from hma.world.transmission import LIMIT, lever, rates, targets, torques, volume


@pytest.fixture(scope="module")
def machine():
    return articulated_model(tracks=True)


@pytest.fixture
def stroke(machine):
    start = machine.key_qpos[0].copy()
    end = start.copy()
    start[8:11], end[8:11] = machine.jnt_range[2:5].T
    end[7] = 5 * np.pi
    end[11:] = [11, 12, 14, 17, 21, -32, -28, -24, -23, -18]
    return start, end


def _pin_lengths(machine, q):
    data = mj.MjData(machine)
    data.qpos[:] = q
    sync(machine, data)
    return np.array(
        [
            np.linalg.norm(data.body(name + "_rod").xpos - data.body(name + "_barrel").xpos)
            for name in ("boom", "arm", "bucket")
        ]
    )


def test_sweep_matches_pins_and_unwrapped_motors(machine, stroke):
    start, end = stroke
    end[:7] = [2, -1, 0.3, 0.8, 0.6, 0, 0]
    swept = volume(end) - volume(start)
    travel = _pin_lengths(machine, end) - _pin_lengths(machine, start)
    bore = np.square([0.105, 0.115, 0.100])
    rod = np.square([0.070, 0.080, 0.070])
    areas = np.column_stack((bore, rod - bore)) * np.pi / 4
    np.testing.assert_allclose(swept[1:4], (travel * [2, 1, 1])[:, None] * areas, rtol=1e-9)
    rotation = np.array([5 * np.pi, 15, -25])
    displacement = np.array([34_000 / 32.3e6, 17_850 / 34.3e6, 17_850 / 34.3e6])
    np.testing.assert_allclose(swept[[0, 4, 5]], (rotation * displacement)[:, None] * [1, -1])


def test_pressure_work_over_full_stroke(stroke):
    start, end = stroke
    pressure = 1e6 * np.array([[7, 18], [8, 2], [4, 21], [24, 3], [9, 8], [5, 25]])
    hydraulic = (pressure * (volume(end) - volume(start))).sum(axis=1)
    path = np.linspace(start, end, 257)
    midpoint = (path[1:] + path[:-1]) / 2
    torque = np.array([torques(lever(q), pressure) for q in midpoint])
    work = (torque * np.diff(path[:, 7:], axis=0)).sum(axis=0)
    mechanical = np.r_[work[:4], work[4:9].sum(), work[9:].sum()]
    np.testing.assert_allclose(mechanical, hydraulic, rtol=1e-5)


@pytest.mark.parametrize("direction", [-1, 0, 1])
def test_volume_rates_and_power_with_unequal_roller_speeds(machine, direction):
    v = np.arange(20, dtype=float)
    v[6:] = direction * np.array([2, -1, 3, -2, 2, 5, 6, 1, -4, -7, 2, -6, -1, -3])
    speed = direction * np.array([2, -1, 3, -2, 2, -3])
    np.testing.assert_array_equal(rates(v), speed)
    pressure = 1e6 * np.arange(1, 13).reshape(6, 2)
    h = 1e-6
    for angles in np.linspace(*machine.jnt_range[2:5].T, 17):
        q = machine.key_qpos[0].copy()
        q[8:11] = angles
        before, after = q.copy(), q.copy()
        mj.mj_integratePos(machine, before, v, -h)
        mj.mj_integratePos(machine, after, v, h)
        flow = (volume(after) - volume(before)) / (2 * h)
        jac = lever(q)
        np.testing.assert_allclose(flow, jac * speed[:, None], atol=1e-11)
        power = torques(jac, pressure) @ v[6:]
        assert power == pytest.approx((pressure * flow).sum(), abs=0.001)


def test_pressure_targets_reverse_and_saturate(machine):
    jac = lever(machine.key_qpos[0])
    limits = np.array([32.3e6] + [34.3e6] * 5)
    np.testing.assert_array_equal(np.broadcast_to(LIMIT, (6, 2)).T, [limits, limits])
    np.testing.assert_array_equal(targets(jac, np.zeros(6)), 0)
    np.testing.assert_array_equal(torques(jac, np.zeros((6, 2))), 0)
    for sign in (-1, 1):
        effort = sign * np.array([17_000, -20_000, 10_000, -5_000, 8_000, -12_000])
        pressure = targets(jac, effort)
        assert np.all((pressure >= 0) & (pressure <= LIMIT))
        active = np.array([1, 1, 1, -1, 1, -1]) * sign
        powered = np.column_stack((active > 0, active < 0))
        np.testing.assert_array_equal(pressure > 0, powered)
        expected = np.r_[effort[:4], [sign * 1600] * 5, [-sign * 2400] * 5]
        np.testing.assert_allclose(torques(jac, pressure), expected)
        clipped = targets(jac, 1000 * effort)
        np.testing.assert_array_equal(clipped, powered * limits[:, None])
        motors = torques(jac, clipped)
        assert motors[0] == pytest.approx(sign * 34_000)
        np.testing.assert_allclose(motors[4:], sign * np.repeat([3570, -3570], 5))
