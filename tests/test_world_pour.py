"""A uniform pour from the 850 mm opening, before any impact or surface spreading."""

import os

import numpy as np
import pytest

from hma.world.material import SAND
from test_world_cutting import Bed

WIDTH = 0.85
G = 9.81
DROP = G * (0.68 - 0.4 * np.tan(np.pi / 6))
LENGTH = np.hypot(0.68, 0.4)


@pytest.fixture(params=["cpu", "cuda:0"] if os.environ.get("HMA_TEST_CUDA") == "1" else ["cpu"])
def device(request):
    return request.param


def test_shifted_catches_and_longitudinal_flux_refine_with_rate(device):
    centres = np.linspace(-0.475, 0.475, 9501)
    left = centres - 0.05
    right = centres + 0.05
    overlap = np.minimum(right, WIDTH / 2) - np.maximum(left, -WIDTH / 2)
    expected = 120 * overlap / WIDTH
    speed = np.sqrt(2 * DROP)
    flow = SAND.capacity * speed / (2 * LENGTH)
    worst = []
    for hz in (256, 512, 1024):
        bed = Bed(device, dt=1 / hz, dx=0.1)
        bed.tool.inventory.assign(np.array([[120.0, 120, 0, 0]]))
        for _ in range(hz // 8):
            bed.step(0, 2, pitch=90)
        bed.tool.check()
        np.testing.assert_allclose(bed.tool.inventory.numpy()[0], [120, 0, 0, 120])
        packets = bed.tool.particles.numpy()[0]
        x, y, z, mass = packets[packets[:, 3] > 0].T
        assert mass.sum() == pytest.approx(120)
        assert np.max(abs(y)) < WIDTH / 2
        order = np.argsort(y)
        cumulative = np.r_[0, mass[order].cumsum()]
        lo, hi = np.searchsorted(y[order], [left, right])
        caught = cumulative[hi] - cumulative[lo]
        worst.append(np.max(abs(caught - expected)))
        age = -x * LENGTH / (0.4 * speed)
        np.testing.assert_allclose(z, 2 - 0.68 * speed / LENGTH * age - G * age**2 / 2, atol=1e-6)
        step = np.rint((0.125 - age) * hz).astype(int)
        released = np.bincount(step, weights=mass).cumsum()
        target = np.minimum(120, np.arange(1, len(released) + 1) * flow / hz)
        np.testing.assert_allclose(released, target, atol=0.0001)
    assert worst[0] < 1.5
    assert worst[0] > worst[1] > worst[2]
    assert worst[2] < 0.5


@pytest.mark.parametrize("spin", [-2.0, 2.0])
def test_turning_pour_matches_continuous_moment_and_energy_through_last_fraction(device, spin):
    bed = Bed(device, dt=1 / 256, dx=0.1)
    bed.tool.inventory.assign(np.array([[30.0, 30, 0, 0]]))
    variance = WIDTH**2 / 12
    speed = np.sqrt(2 * DROP - (0.4 * spin) ** 2)
    flow = SAND.capacity * speed / (2 * LENGTH)
    remaining = 30.0
    for i in range(int(np.ceil(remaining / (flow * bed.tool.dt)))):
        angle = spin * i * bed.tool.dt
        bed.step(0, 2, pitch=90, yaw=np.degrees(angle), omega=(0, 0, spin))
        bed.tool.check()
        launch = bed.tool._flight.launch.numpy()[0]
        mass = min(remaining, flow * bed.tool.dt)
        remaining -= mass
        assert launch["dumped"] == pytest.approx(mass, abs=1e-5)
        direction = np.array([-0.4 * np.cos(angle), -0.4 * np.sin(angle), -0.68]) / LENGTH
        momentum = mass * speed * direction
        moment = np.cross([0, 0, 2], momentum) + [0, 0, mass * variance * spin]
        np.testing.assert_allclose(launch["momentum"], momentum, atol=3e-5)
        np.testing.assert_allclose(launch["angular"], moment, atol=6e-5)
    assert bed.tool.inventory.numpy()[0, 1] == 0
    packets = bed.tool.particles.numpy()[0]
    velocity = bed.tool._flight.velocity.numpy()[0]
    energy = 0.5 * (velocity**2).sum(axis=1) + G * (packets[:, 2] - 2)
    assert packets[:, 3] @ energy == pytest.approx(15 * (speed**2 + variance * spin**2))


def test_open_mouth_and_selected_reset_replay_only_the_selected_world(device):
    bed = Bed(device, count=3, dt=1 / 256, dx=0.1)
    bed.tool.inventory.assign(np.tile([120.0, 120, 0, 0], (3, 1)))
    bed.step(0, 2, pitch=0)
    bed.tool.check()
    first = bed.tool.particles.numpy()[0].copy()
    x, y, _, mass = first[first[:, 3] > 0].T
    np.testing.assert_allclose(x, -0.68, atol=1e-6)
    assert np.average(y**2, weights=mass) == pytest.approx(WIDTH**2 / 12)
    bed.tool.reset(np.array([True, False, False]))
    bed.tool.inventory[0].assign(np.array([120.0, 120, 0, 0]))
    bed.step(0, 2, pitch=0)
    bed.tool.check()
    restarted, continued, control = bed.tool.particles.numpy()
    np.testing.assert_array_equal(restarted, first)
    np.testing.assert_array_equal(continued, control)
    assert len(np.unique(continued[continued[:, 3] > 0, 1])) == 2 * len(y)
