"""Separate parked belt roll from base slip under sustained loads on rigid ground."""

import os

import numpy as np
import pytest

from hma.world.cycle import Cycle, command
from hma.world.drive import RADIUS, ROLLERS, TRACTION
from hma.world.hydraulic import demands
from hma.world.transmission import rates

READY = command(0)[1]


def _travel(q):
    return q[..., 11:].reshape(*q.shape[:-1], 2, ROLLERS).mean(axis=-1) * RADIUS


def _grade(hz, degrees):
    w = Cycle(device="cpu", hydraulic=True, hz=hz)
    angle = np.radians(degrees)
    w.model.opt.gravity[:] = 9.81 * np.array([np.sin(angle), 0, -np.cos(angle)])
    w.reset()
    return w


@pytest.mark.parametrize("pull", [-10_000, 10_000])
def test_sustained_pull_deflects_belts_without_continued_roll(pull):
    w = _grade(256, 0)
    w.data.qfrc_applied[0] = pull
    for _ in range(w.hz):
        w.drive(READY, 0, 0)
    held = _travel(w.data.qpos)
    assert np.all((0 < held * np.sign(pull)) & (abs(held) < 0.002))
    for _ in range(w.hz):
        w.drive(READY, 0, 0)
        np.testing.assert_allclose(_travel(w.data.qpos), held, atol=1e-5)
    w.data.qfrc_applied[0] = 0
    for _ in range(w.hz):
        w.drive(READY, 0, 0)
    np.testing.assert_allclose(_travel(w.data.qpos), 0, atol=1e-5)


def test_braking_from_one_metre_per_second_does_not_pull_the_machine_back():
    w = _grade(256, 0)
    for _ in range(w.hz):
        w.drive(READY, 1, 1)
    assert w.data.qvel[0] == pytest.approx(1, abs=0.01)
    start = peak = w.data.qpos[0]
    for _ in range(w.hz):
        w.drive(READY, 0, 0)
        peak = max(peak, w.data.qpos[0])
    assert peak - start == pytest.approx(0.097, abs=0.005)
    assert peak - w.data.qpos[0] < 0.002


@pytest.mark.parametrize("hz", [256, 512])
@pytest.mark.parametrize("degrees", [-10, 10])
def test_park_and_release_on_grade(hz, degrees):
    w = _grade(hz, degrees)
    shaft = residual = 0.0
    for i in range(2 * hz):
        if i == hz:
            start = w.data.qpos[0]
            belts = _travel(w.data.qpos)
        w.drive(READY, 0, 0)
        shaft += w.reading["shaft"] / hz
        residual += w.reading["residual"]
        if i >= hz:
            assert abs(w.data.qvel[0]) < 0.005
    assert abs(w.data.qpos[0] - start) < 0.005
    np.testing.assert_allclose(_travel(w.data.qpos), belts, atol=0.00005)
    assert abs(w.data.qpos[0]) < 0.02
    assert abs(residual) < 0.02 * shaft
    assert np.max(np.abs(rates(w.data.qvel)[4:])) * RADIUS < 0.001
    w.drive(READY, None, None)
    np.testing.assert_array_equal(w.data.ctrl[4:], 0)
    for _ in range(hz // 8):
        w.drive(READY, None, None)
    assert np.sign(degrees) * w.data.qvel[0] > 0.15


def test_brakes_saturate_and_clear_independently_on_reversal_and_release():
    w = _grade(256, 0)
    m, d, oil = w.model, w.data, w.oil
    d.qvel[10:] = 0.1
    for _ in range(w.hz):
        effort = oil.request(m, d, READY, 0, 0)
    np.testing.assert_allclose(effort[4:], -TRACTION * RADIUS)
    d.qvel[10 : 10 + ROLLERS] *= -1
    fresh = demands(m, d, READY, 0, 0)
    reversed_belt = oil.request(m, d, READY, 0, 0)
    assert reversed_belt[4] == fresh[4]
    assert reversed_belt[5] == effort[5]
    d.qvel[10 : 10 + ROLLERS] *= -1
    assert oil.request(m, d, READY, 0, 0)[4] == -fresh[4]
    release = oil.request(m, d, READY, -0.5, 0)
    assert release[4] == demands(m, d, READY, -0.5, 0)[4]
    assert release[5] == effort[5]
    parked = oil.request(m, d, READY, 0, 0)
    assert parked[4] == demands(m, d, READY, 0, 0)[4]
    assert parked[5] < parked[4]
    oil.apply(d, command=np.zeros((6, 2)))
    np.testing.assert_array_equal(oil.request(m, d, READY, 0, 0)[4:], parked[4])


@pytest.mark.skipif(os.getenv("HMA_TEST_CUDA") != "1", reason="set HMA_TEST_CUDA=1")
@pytest.mark.parametrize("hz", [256, 512])
def test_rigid_batch_holds_and_resets_only_the_selected_brake(hz):
    from hma.world.batch import Batch

    w = _grade(hz, 10)
    batch = Batch(w.model, 2)
    block = np.tile(np.r_[READY, 0, 0], (hz, 2, 1))
    batch.run(block)
    q, v, _, oil = batch.snapshot()
    for _ in range(hz):
        w.drive(READY, 0, 0)
    np.testing.assert_allclose(q[:, 0], w.data.qpos[0], atol=0.001)
    np.testing.assert_allclose(v[:, 0], w.data.qvel[0], atol=0.001)
    np.testing.assert_allclose(oil["pressure"][0, 4:], w.reading["pressure"][4:], atol=50_000)
    batch.run(block)
    held, _, _, oil = batch.snapshot()
    np.testing.assert_allclose(_travel(held), _travel(q), atol=0.00005)
    batch.reset(np.array([True, False]))
    batch.run(block[:1])
    after = batch.snapshot()[3]["command"]
    np.testing.assert_array_equal(after[0, 4:], 0)
    np.testing.assert_allclose(after[1, 4:], oil["command"][1, 4:], atol=10_000)
