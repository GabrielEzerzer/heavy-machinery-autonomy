import os
from types import SimpleNamespace

import numpy as np
import pytest

wp = pytest.importorskip("warp")
throughput = pytest.importorskip("hma.world.throughput")


def test_tanh_gradient():
    with wp.ScopedDevice("cpu"):
        x = wp.array([[2.0, -1.0]], dtype=float)
        weight = wp.ones((2, 1), dtype=float, requires_grad=True)
        y = wp.empty((1, 1), dtype=float, requires_grad=True)
        with wp.Tape() as tape:
            wp.launch(throughput._layer, y.shape, inputs=[x, weight], outputs=[y])
        tape.backward(grads={y: y})
        expected = np.tanh(1.0)
        np.testing.assert_allclose(
            weight.grad.numpy(), x.numpy().T * expected * (1 - expected**2), rtol=1e-6
        )


def test_observation_and_update():
    with wp.ScopedDevice("cpu"):
        proxy = throughput._Proxy(2)
        q = np.zeros((2, 21))
        q[:, 3:7] = [[1, 0, 0, 0], [0, 1, 0, 0]]
        q[1, 7:11] = [1, 2, 3, 4]
        v = np.arange(40).reshape(2, 20) / 10
        oil = np.zeros((2, 104))
        oil[1, :12] = np.arange(12) * 1e6
        wp.launch(
            throughput._observe,
            2,
            inputs=[wp.array(q, dtype=float), wp.array(v, dtype=float), wp.array(oil)],
            outputs=[proxy.obs],
        )
        obs = proxy.obs.numpy()
        np.testing.assert_allclose(obs[0, -3:], [0, 0, 1])
        np.testing.assert_allclose(
            obs[1], np.r_[0:12, 1:5, v[1, 6:10], 3.2, 3.7, v[1, 3:6], 0, 0, -1]
        )
        before = [w.numpy().copy() for w, _ in proxy.layers]
        proxy.update()
        for old, (weight, _) in zip(before, proxy.layers, strict=True):
            assert np.isfinite(weight.numpy()).all()
            assert np.any(old != weight.numpy())


@pytest.mark.skipif(os.environ.get("HMA_TEST_CUDA") != "1", reason="set HMA_TEST_CUDA=1")
@pytest.mark.parametrize("count,hz", [(1, 256), (3, 512), (3, 1024)])
def test_schedule(count, hz):
    stride = hz // 32
    events = []
    with wp.ScopedDevice("cuda:0"):
        batch = SimpleNamespace(
            device=wp.get_device(),
            count=count,
            dt=1 / hz,
            d=SimpleNamespace(qpos=wp.zeros((count, 21)), qvel=wp.zeros((count, 20))),
            oil=wp.zeros((count, 104), dtype=wp.float64),
            reset=events.append,
            run=events.append,
        )
        commands = np.arange(2 * stride * count * 6).reshape(2 * stride, count, 6) / 100
        with pytest.raises(ValueError, match="32 Hz intervals"):
            throughput.measure(batch, commands[:-1])
        result = throughput.measure(batch, commands, repeats=2)
    masks = [np.arange(count) % 2 == i for i in range(min(count, 2))]
    for actual, expected in zip(
        events, [*masks, commands[:stride], commands[stride:]] * 3, strict=True
    ):
        np.testing.assert_array_equal(actual, expected)
    assert result["decisions"] == 4 * count
    assert result["rollout_bytes"] == 2 * count * (28 + 6) * 4
    assert len(result["cuda_free_bytes_before_and_after_each_schedule"]) == 4
    assert len(result["runs"]) == 2
    assert all(value > 0 for run in result["runs"] for value in run.values())
    assert result["env_steps_per_s"] == pytest.approx(4 * stride * count / result["seconds"])
    assert result["physics_hz"] == hz
    assert result["decisions_per_s"] == result["env_steps_per_s"] / stride
    assert result["hours_per_million_decisions"] == pytest.approx(
        1e6 / result["decisions_per_s"] / 3600
    )
