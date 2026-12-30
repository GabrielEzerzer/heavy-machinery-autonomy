from types import SimpleNamespace

import numpy as np
import pytest

wp = pytest.importorskip("warp")
throughput = pytest.importorskip("hma.world.throughput")


@pytest.mark.cuda
@pytest.mark.parametrize("count,hz", [(1, 256), (3, 512), (3, 1024)])
def test_schedule(count, hz):
    stride = hz // 32
    events = []
    with wp.ScopedDevice("cuda:0"):
        batch = SimpleNamespace(
            device=wp.get_device(),
            count=count,
            dt=1 / hz,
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
    assert len(result["cuda_free_bytes_before_and_after_each_schedule"]) == 4
    assert len(result["runs"]) == 2
    assert all(value > 0 for run in result["runs"] for value in run.values())
    assert result["env_steps_per_s"] == pytest.approx(4 * stride * count / result["seconds"])
    assert result["physics_hz"] == hz
    assert result["decisions_per_s"] == result["env_steps_per_s"] / stride
    assert result["hours_per_million_decisions"] == pytest.approx(
        1e6 / result["decisions_per_s"] / 3600
    )
