from dataclasses import replace

import numpy as np
import pytest

from hma.extraction.control import ROW, Controller
from hma.extraction.feedback import WINDOW, Patch, measure, weigh
from hma.world.dig import FPS
from hma.world.memory import CURRENT, DISTURBED, UNKNOWN
from hma.world.sensors import Sensors


def packets(count=WINDOW):
    sensors = Sensors(np.random.default_rng(42), ideal=True)
    q = np.zeros(21)
    q[3] = 1
    q[7:11] = (0, -0.68, 1.89, 1.71)
    pressure = np.zeros((6, 2))
    pressure[1, 0] = 7.2e6
    return [sensors.observe(i, q, np.zeros(20), pressure) for i in range(count)]


def test_matched_lift_requires_fresh_quiet_pressure():
    empty = packets()
    carry = packets()
    for p in carry:
        p["pressure"][1, 0] += 1.4e6
    t = WINDOW / FPS
    assert weigh(carry, empty, t).retained
    assert not weigh(empty, empty, t).retained
    assert not weigh(carry, empty, t + 1)
    assert not weigh(carry[1:] + carry[-1:], empty, t)
    for p in carry:
        p["pressure"][1, 0] -= 1.3e6
    assert not weigh(carry, empty, t).retained
    for p in carry:
        p["pressure"][1, 0] += 1.3e6
        p["velocity"][1] = 0.3
    assert not weigh(carry, empty, t)
    assert not weigh(carry, carry, t)


def test_delivered_history_ignores_hidden_fields_and_marks_repeats():
    a, b = Controller(), Controller()
    command = np.zeros(6)
    for i, packet in enumerate(packets()):
        a.receive(packet, command, 1, i)
        b.receive(dict(packet, hidden_result=i**2), command, 1, i)
    rows = [row for row, _ in a.history]
    assert np.array_equal(rows, [row for row, _ in b.history])
    assert all(row[-1] == 1 and len(row) == ROW - 1 for row in rows)
    a.receive(packet, command, 1, i + 1)
    assert a.history[-1][0][-1] == 0
    with pytest.raises(ValueError):
        b.receive(packet, command, 1, 1)


PATCH = Patch(0.0, 3.8, 5.8, 0.0, 1.0, 0.22, 0.05, 0.05)


def terrain(t):
    return {
        key: np.full((400, 400), x)
        for key, x in (
            ("height", 0.0),
            ("state", CURRENT),
            ("variance", 0.00001),
            ("sigma", 0.01),
            ("seen_s", t),
        )
    }


def test_relative_net_change_and_stale_ground():
    area, border, ring = PATCH.regions()
    before = terrain(0.0)
    view = terrain(2.0)
    view["height"][area] -= PATCH.depth()[area] * 0.8

    def read(patch=PATCH):
        return measure(patch, before, view, 1, 2)

    result = read()
    assert result["status"] == "measurable"
    assert result["relative_progress"] == pytest.approx(0.8)
    assert read() == result
    assert read(replace(PATCH, depth_m=0.01))["status"] == "limit"
    view["height"][area] = -0.01
    assert read(replace(PATCH, depth_m=0.01))["status"] == "unresolved"
    view["height"][area] = -0.18
    view["height"][border] = 0.18 * area.sum() / border.sum()
    assert read()["relative_progress"] <= 1e-10
    view["height"][border] = 0.0
    view["height"][ring] = 0.08
    assert read()["status"] == "insufficient_view"
    view["height"][ring] = 0.0
    view["seen_s"][area] = 0.5
    assert read()["status"] == "insufficient_view"
    view["seen_s"][area] = 2.0
    for state in (DISTURBED, UNKNOWN):
        view["state"][area] = state
        assert read()["current_share"] == 0
