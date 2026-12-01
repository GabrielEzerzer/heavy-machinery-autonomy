"""The informed tracker of the ceiling check: its command passes back through the drawn valve to the
opening it asked for, and on the nominal machine it sends the baseline's command."""

import numpy as np

from hma.hydraulics import NOMINAL, BaseController, draw_machine
from hma.hydraulics.params import CURVE_SEGMENTS
from hma.train.ceiling import InformedController, command_for
from hma.train.footing import rear_pivot
from hma.train.task import PropPath, Settings, draw_task

POINTS = np.arange(CURVE_SEGMENTS + 1, dtype=float)


def _valve(command, machine):
    opening = np.maximum(np.abs(command) - machine.deadband, 0.0) / (1.0 - machine.deadband)
    area = np.array([np.interp(o * CURVE_SEGMENTS, POINTS, machine.curve[j]) * machine.gain[j]
                     for j, o in enumerate(opening)])
    return np.sign(command) * np.minimum(area, 1.0)


def test_the_command_opens_the_drawn_valve_to_the_asked_area():
    rng = np.random.default_rng(0)
    for seed in range(20):
        machine = draw_machine(10_000_000 + seed)
        area = rng.uniform(0.05, 0.85, 4) * rng.choice((-1.0, 1.0), 4)
        np.testing.assert_allclose(_valve(command_for(area, machine, 0.02), machine), area,
                                   atol=1e-12)


def test_on_the_nominal_machine_it_sends_the_baseline_command():
    pivot = rear_pivot()
    task = draw_task(10_000_003, Settings(), pivot, lambda x, y: 0.0, 0.1)
    path = PropPath(task, pivot)
    base = BaseController(path, 10.0)
    informed = InformedController(path, 10.0, NOMINAL)
    rng = np.random.default_rng(1)
    for t in np.arange(0.0, task.length, 0.7):
        q = base.reference(t) + rng.uniform(-0.05, 0.05, 4)
        pressures = rng.uniform(0.5e6, 20e6, (4, 2))
        np.testing.assert_allclose(informed(t, q, pressures), base(t, q, pressures), atol=1e-12)
