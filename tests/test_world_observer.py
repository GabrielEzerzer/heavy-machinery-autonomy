"""Pressure and encoder feedback under unmeasured tool loads."""


import mujoco as mj
import numpy as np
import pytest

from hma.world import hydraulic, transmission
from hma.world.articulation import articulated_model
from hma.world.balance import PAYLOAD_CENTRE


def _ready(model):
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, 0)
    mj.mj_forward(model, data)
    return data, hydraulic.Circuit(model, data)


def test_hidden_wrench_and_acceleration_cannot_change_requests():
    m = articulated_model(tracks=True)
    d, a = _ready(m)
    b = hydraulic.Circuit(m, d)
    target = d.qpos[7:11].copy()
    for speed in (0.0, 0.001, -0.003):
        d.qvel[7] = speed
        mj.mj_forward(m, d)
        expected = a.request(m, d, target, 0, 0)
        d.qfrc_applied[7] += 20_000
        d.xfrc_applied[m.body("bucket").id, 2] -= 7000
        d.qacc[:] += 100
        np.testing.assert_array_equal(b.request(m, d, target, 0, 0), expected)
    d.qvel[7] = 50
    a.request(m, d, target, 0, 0)
    assert np.all(abs(a.compensation) < hydraulic.LOAD_LIMIT)


@pytest.mark.parametrize("hz", [256, 512])
def test_full_bucket_step_is_detected_after_motion_and_held(hz):
    m = articulated_model(tracks=True)
    m.opt.timestep = 1 / hz
    d, circuit = _ready(m)
    target = d.qpos[7:11].copy()
    height, correction = [], []
    for k in range(-hz // 2, hz):
        mj.mj_step1(m, d)
        if k >= 0:
            bucket = d.body("bucket")
            point = bucket.xpos + bucket.xmat.reshape(3, 3) @ PAYLOAD_CENTRE
            weight = np.array([0, 0, -720 * 9.81])
            d.qfrc_applied.fill(0)
            mj.mj_applyFT(m, d, weight, np.zeros(3), point, bucket.id, d.qfrc_applied)
        circuit.apply(d, circuit.request(m, d, target, 0, 0))
        if k >= 0:
            height.append(d.site("bucket_tip").xpos[2])
            correction.append(circuit.compensation[1])
        mj.mj_step2(m, d)
        circuit.settle(d)
    assert abs(correction[0]) < 100
    assert -10_000 < correction[1] < -1000
    assert correction[-1] == pytest.approx(-d.qfrc_applied[7], rel=0.01)
    assert height[0] - min(height) < 0.02
    assert abs(height[0] - height[-1]) < 0.005


@pytest.mark.cuda
def test_cuda_observes_only_after_motion_and_resets_one_history():
    import warp as wp

    from hma.world.batch import Batch

    m = articulated_model(tracks=True)
    d, circuit = _ready(m)
    target = d.qpos[7:11].copy()
    commands = np.tile(np.r_[target, 0, 0], (1, 3, 1))
    forces = np.zeros((3, m.nv), dtype=np.float32)
    forces[:2, 7] = 20_000
    loads = wp.array(forces, device="cuda:0")

    class Terrain:
        def reset(self, mask):
            pass

        def apply(self, data):
            wp.copy(data.qfrc_applied, loads)

    batch = Batch(m, 3, terrain=Terrain())
    for k in range(8):
        q, v, _, oil = batch.snapshot()
        d.qpos[:], d.qvel[:] = q[0], v[0]
        mj.mj_forward(m, d)
        circuit.sample[...] = oil[0]
        effort = circuit.request(m, d, target, 0, 0)
        expected = transmission.targets(transmission.lever(d.qpos), effort)
        batch.run(commands)
        actual = batch.snapshot()[3]["command"]
        np.testing.assert_allclose(actual[0], expected, atol=100)
        if k == 0:
            np.testing.assert_array_equal(actual[0], actual[2])
            initial = actual[0].copy()
        elif k == 1:
            assert actual[0, 1, 0] > actual[2, 1, 0] + 100_000
    batch.reset(np.array([True, False, False]))
    batch.run(commands)
    after = batch.snapshot()[3]["command"]
    np.testing.assert_array_equal(after[0], initial)
    assert after[1, 1, 0] > after[0, 1, 0] + 1e6


def _pushed_bucket(hz, load):
    """Bucket angle in degrees, 32 times a second for half a second, under a hinge load in N m."""
    m = articulated_model(tracks=True)
    m.opt.timestep = 1 / hz
    d, circuit = _ready(m)
    target, path = d.qpos[7:11].copy(), []
    target[3] -= 1
    for k in range(hz // 2):
        mj.mj_step1(m, d)
        d.qfrc_applied[9] = load((k + 0.5) / hz)
        circuit.apply(d, circuit.request(m, d, target, 0, 0))
        mj.mj_step2(m, d)
        circuit.settle(d)
        if (k + 1) % (hz // 32) == 0:
            path.append(d.qpos[10])
    return np.degrees(path)


@pytest.mark.parametrize(
    ("load", "degrees"),
    [(lambda t: 40_000 * t, 0.3), (lambda t: 20_000 * np.sin(4 * np.pi * t), 0.6)],
    ids=["growing", "reversing"],
)
def test_a_pushed_bucket_takes_the_same_path_at_the_working_rate_as_at_a_fine_one(load, degrees):
    assert np.abs(_pushed_bucket(256, load) - _pushed_bucket(1024, load)).max() < degrees
