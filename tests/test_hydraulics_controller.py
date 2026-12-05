from dataclasses import replace

import mujoco
import numpy as np
import pytest

from hma.hydraulics import (
    NOISE,
    NOMINAL,
    RANGES,
    BaseController,
    CentredController,
    Circle,
    Hydraulics,
    StraightLine,
    draw_machine,
)
from hma.hydraulics import circuit as c
from hma.hydraulics.circuit import full_speed, valve_opening
from hma.hydraulics.controller import (
    CENTRED_DEADBAND,
    CENTRED_LATENCY,
    CENTRED_LEAD,
    CONTROLLER_RAMP,
    across_deadband,
)
from hma.machine import forward_kinematics, load_scene
from scenes import dig_pit

LINE = StraightLine((5.0, -1.5, 0.5), (6.5, 1.0, -0.5), 1.4, 4.0)
CIRCLE = Circle((5.5, 0.0, 0.0), 0.6, 1.4, 7.0)


def steepest_curve():
    low, high = RANGES["curve_weight"]
    weights = np.array([high, low, low, low])
    return np.tile(np.concatenate([[0.0], np.cumsum(weights) / weights.sum()]), (4, 1))


def worst_corner(deadband):
    top = {name: RANGES[name][1] for name in RANGES}
    return replace(NOMINAL, delay=np.full(4, top["delay"]), lag=np.full(4, top["lag"]),
                   sensor_latency=top["sensor_latency"], gain=np.full(4, top["gain"]),
                   spool_flow=np.full(4, top["spool_flow"]), curve=steepest_curve(),
                   deadband=np.full(4, deadband), backlash=np.full(4, top["backlash"]),
                   bulk_modulus=RANGES["bulk_modulus"][0],
                   position_noise=NOISE["position"], velocity_noise=NOISE["velocity"],
                   pressure_noise=NOISE["pressure"], seed=4242)


def late_swing(machine, hold):
    model = dig_pit(load_scene(1, weld=True))
    data = mujoco.MjData(model)
    controller = BaseController(LINE, 10.0)
    layer = Hydraulics(model, data, [machine])
    layer.reset(0, machine, pose=controller.reference(0.0))
    tips = []
    for _ in range(round((LINE.duration + hold) * 10)):
        seen = layer.observe()
        layer.act(controller(data.time, seen.positions[0], seen.pressures[0])[None])
        for _ in range(layer.steps_per_decision):
            layer.step()
        tips.append(forward_kinematics(layer.true_state().positions[0])[0])
    return np.ptp(np.array(tips[-20:]), axis=0).max()


def tip_errors(path, machine, control_hz, hold=0.5):
    model = dig_pit(load_scene(1, weld=True))
    data = mujoco.MjData(model)
    controller = BaseController(path, control_hz)
    layer = Hydraulics(model, data, [machine], control_hz=control_hz)
    layer.reset(0, machine, pose=controller.reference(0.0))
    errors = []
    for _ in range(round((path.duration + hold) * control_hz)):
        seen = layer.observe()
        layer.act(controller(data.time, seen.positions[0], seen.pressures[0])[None])
        for _ in range(layer.steps_per_decision):
            layer.step()
            tip, _ = forward_kinematics(layer.true_state().positions[0])
            errors.append(np.linalg.norm(tip - path(data.time)[0]))
    return np.array(errors)


@pytest.mark.parametrize("control_hz", [10.0, 20.0])
def test_nominal_machine_follows_a_straight_line_and_a_delay_makes_it_worse(control_hz):
    nominal = tip_errors(LINE, NOMINAL, control_hz)
    assert nominal.mean() < 0.45
    assert nominal.max() < 0.85
    delayed = tip_errors(LINE, replace(NOMINAL, delay=np.full(4, 0.5)), control_hz)
    assert delayed.mean() > nominal.mean()
    assert delayed.max() > 1.2 * nominal.max()


def test_base_controller_closes_in_on_the_slowest_machine_in_range():
    slowest = replace(NOMINAL, delay=np.full(4, RANGES["delay"][1]),
                      lag=np.full(4, RANGES["lag"][1]))
    errors = tip_errors(LINE, slowest, 10.0, hold=10.0)
    assert errors[-200:].max() < 0.7 * errors.max()
    assert errors[-1] < errors[-200]


@pytest.mark.parametrize(("deadband", "hold", "bound"),
                         [(0.0, 30.0, 0.2), (RANGES["deadband"][1], 10.0, 0.03)])
def test_base_controller_swings_little_on_the_worst_corner_of_every_range(deadband, hold, bound):
    assert late_swing(worst_corner(deadband), hold) < bound


def test_base_controller_settles_on_drawn_machines_that_swing_at_a_higher_gain():
    for seed in (64, 69, 40, 74, 93):
        assert late_swing(draw_machine(seed), hold=10.0) < 0.05


def test_nominal_machine_follows_a_circle():
    errors = tip_errors(CIRCLE, NOMINAL, 10.0)
    assert errors.mean() < 0.3
    assert errors.max() < 0.6


def test_paths_start_and_end_at_rest_on_their_endpoints():
    np.testing.assert_allclose(LINE(0.0)[0], LINE.start)
    np.testing.assert_allclose(LINE(LINE.duration + 1.0)[0], LINE.end)
    np.testing.assert_allclose(CIRCLE(0.0)[0], CIRCLE(CIRCLE.duration)[0], atol=1e-12)
    radius = np.linalg.norm(CIRCLE(CIRCLE.duration / 3)[0] - CIRCLE.centre)
    assert radius == pytest.approx(CIRCLE.radius)
    for path in (LINE, CIRCLE):
        assert np.linalg.norm(path(1e-3)[0] - path(0.0)[0]) < 1e-6


def test_reference_follows_inverse_kinematics_and_refuses_unreachable_paths():
    controller = BaseController(LINE, 10.0)
    tip, pitch = forward_kinematics(controller.reference(2.0))
    np.testing.assert_allclose(tip, LINE(2.0)[0], atol=1e-9)
    assert pitch == pytest.approx(LINE.pitch)
    with pytest.raises(ValueError):
        BaseController(StraightLine((5, 0, 0), (20, 0, 0), 1.4, 2.0), 10.0).reference(2.0)


def test_command_is_feedforward_plus_proportional_error_in_valve_units():
    controller = BaseController(LINE, 10.0)
    end = LINE.duration + 1.0
    q = controller.reference(end)
    pressures = np.full((4, 2), 5.0e6)
    at_rest = controller(end, q, pressures)
    assert np.all(np.abs(at_rest) < 1e-12)
    pushed = controller(end, q - 0.01, pressures)
    speed = np.full(4, controller.gain * 0.01)
    np.testing.assert_allclose(pushed - at_rest, speed / full_speed(q - 0.01, speed))


def test_the_centred_controller_takes_the_middle_of_the_latency_and_dead_band_ranges():
    assert RANGES["delay"][0] + RANGES["lag"][0] < CENTRED_LEAD < sum(RANGES["delay"]) / 2 + sum(
        RANGES["lag"]) / 2
    assert CENTRED_LATENCY == pytest.approx(0.1)
    assert CENTRED_DEADBAND == pytest.approx(0.125)


def test_the_dead_band_jump_starts_at_the_dead_band_and_ends_at_a_full_command():
    opening = np.array([0.0, CONTROLLER_RAMP / 2, -CONTROLLER_RAMP, 0.5, -1.0, 2.0])
    np.testing.assert_allclose(across_deadband(opening, 0.125, CONTROLLER_RAMP), [
        0.0, 0.0625 + 0.875 * 0.01, -(0.125 + 0.875 * 0.02), 0.125 + 0.875 * 0.5, -1.0, 1.0])
    np.testing.assert_array_equal(across_deadband(opening, 0.0, CONTROLLER_RAMP),
                                  np.clip(opening, -1.0, 1.0))


def test_the_centred_command_is_feedback_on_the_late_reference_through_the_valve_and_dead_band():
    controller = CentredController(LINE, 10.0)
    end = LINE.duration + 1.0
    q = controller.reference(end)
    pressures = np.full((4, 2), 5.0e6)
    assert np.all(controller(end, q, pressures) == 0.0)
    speed = np.full(4, controller.gain * 0.01)
    expected = across_deadband(valve_opening(q - 0.01, speed, pressures, CONTROLLER_RAMP),
                               CENTRED_DEADBAND, CONTROLLER_RAMP)
    np.testing.assert_allclose(controller(end, q - 0.01, pressures), expected)
    late = LINE.duration + CENTRED_LATENCY / 2
    held = controller.reference(LINE.duration - CENTRED_LATENCY / 2)
    assert controller.reference(late) == pytest.approx(controller.reference(end))
    assert np.any(np.abs(held - controller.reference(end)) > 1e-6)
    np.testing.assert_allclose(controller(late, held, pressures), 0.0, atol=1e-12)


@pytest.mark.parametrize(("area", "lever"), [(0.10, 0.25), (0.25, 0.5), (0.30, 0.75)])
def test_an_overrunning_boom_raise_is_metered_through_the_return_curve(area, lever):
    q = np.array([0.0, -0.5, 1.5, 1.0])
    pressures = np.full((4, 2), c.TANK_PRESSURE)
    pressures[1, 1] = 12.0e6
    outlet = np.sqrt((pressures[1, 1] - c.TANK_PRESSURE) / c.VALVE_DROP)
    raising = np.array([0.0, -1.0, 0.0, 0.0])
    speed = raising * area * outlet * full_speed(q, raising)
    opening = valve_opening(q, speed, pressures, CONTROLLER_RAMP)
    assert opening[1] == pytest.approx(lever)
