"""Compare device-resident cycles with the native hydraulic reference."""

import mujoco as mj
import numpy as np
import pytest

from hma.world import hydraulic, transmission
from hma.world.cycle import Cycle, command
from hma.world.drive import RADIUS, ROLLERS

pytestmark = pytest.mark.cuda


def _block(world, n):
    result = np.empty((n, 6))
    for k in range(n):
        _, target, speed = command((world.index + k) / world.hz, world.combined)
        result[k] = [*target, speed, speed]
    return result


@pytest.mark.parametrize("hz", [256, 512])
def test_independent_cycles_and_masked_reset(hz):
    from hma.world.batch import Batch

    a, b = [Cycle(device="cpu", hydraulic=True, combined=mix, hz=hz) for mix in (False, True)]
    batch = Batch(a.model, 2)
    initial = batch.snapshot()
    commands = np.stack([_block(w, hz) for w in (a, b)], axis=1)
    batch.run(commands)
    before = batch.snapshot()
    history = batch.d.qacc_warmstart.numpy()
    batch.reset(np.array([True, False]))
    for now, start, old in zip(batch.snapshot(), initial, before, strict=True):
        np.testing.assert_array_equal(now[0], start[0])
        np.testing.assert_array_equal(now[1], old[1])
    np.testing.assert_array_equal(batch.d.time.numpy(), [0, 1])
    np.testing.assert_array_equal(batch.d.qacc_warmstart.numpy()[0], 0)
    np.testing.assert_array_equal(batch.d.qacc_warmstart.numpy()[1], history[1])
    b.step(hz)
    commands[:, 1] = _block(b, hz)
    batch.run(commands[:1])
    batch.run(commands[1:])
    q, v, ctrl, oil = batch.snapshot()
    for i, world in enumerate((a, b)):
        world.step(hz)
        np.testing.assert_allclose(q[i], world.data.qpos, atol=1e-3)
        np.testing.assert_allclose(v[i], world.data.qvel, atol=0.005)
        np.testing.assert_allclose(ctrl[i], world.data.ctrl, atol=100)
        np.testing.assert_allclose(oil["pressure"][i], world.reading["pressure"], atol=50_000)
        assert oil["limited"][i] == world.reading["limited"]
    assert oil.dtype == hydraulic.SAMPLE and oil.shape == (2,)
    assert batch.oil.device == batch.d.qpos.device == batch.device


@pytest.mark.parametrize("hz", [256, 512])
def test_fixed_valves_priority_and_actual_work(hz):
    from hma.world.batch import Batch

    priority = np.zeros((6, 2), bool)
    priority[1, 0] = True
    w = Cycle(device="cpu", hydraulic=True, hz=hz, power=15_000, priority=priority)
    batch = Batch(w.model, 1, power=w.power, priority=priority)
    valves = np.zeros((hz // 8, 1, 6, 2))
    valves[:, 0, :, 0] = 20e6
    valves[:, 0, 1, 0] = 10e6
    valves[:, 0, 4:, 1] = 12e6
    for cmd in valves:
        w.drive(None, None, None, valves=cmd[0])
    batch.run(valves[:-2], valves=True)
    last = batch.snapshot()[1]
    batch.run(valves[-2:-1], valves=True)
    before, velocity, _, start = batch.snapshot()
    batch.run(valves[-1:], valves=True)
    q, v, ctrl, oil = batch.snapshot()
    s = oil[0]
    np.testing.assert_array_equal(s["command"], valves[-1, 0])
    np.testing.assert_allclose(q[0], w.data.qpos, atol=0.001)
    np.testing.assert_allclose(v[0], w.data.qvel, atol=0.01)
    np.testing.assert_allclose(s["pressure"], w.reading["pressure"], atol=50_000)
    assert s["limited"] and s["shaft"] == pytest.approx(w.power)
    assert s["rail"] == pytest.approx(w.reading["rail"], rel=0.005)
    w.data.qpos[:] = before[0]
    w.data.qvel[:] = velocity[0]
    circuit = hydraulic.Circuit(w.model, w.data, power=w.power, priority=priority)
    circuit.sample[...] = start[0]
    circuit._speed = transmission.rates(last[0])
    circuit.apply(w.data, command=valves[-1, 0])
    np.testing.assert_allclose(ctrl[0], w.data.ctrl, atol=0.01)
    w.data.ctrl[:] = ctrl[0]
    w.data.qpos[:] = q[0]
    circuit.settle(w.data)
    for field in hydraulic.SAMPLE.names:
        np.testing.assert_allclose(s[field], circuit.sample[field], atol=1e-8, err_msg=field)
    work = ctrl[0] @ (q[0, 7:] - before[0, 7:])
    assert s["work"] == pytest.approx(work, abs=1e-10)
    stored = (0.5 * hydraulic.COMPLIANCE * s["pressure"] ** 2).sum()
    assert s["stored"] == pytest.approx(stored)
    balance = (s["shaft"] - s["loss"]) / hz - work - stored + start["stored"][0]
    assert s["residual"] == pytest.approx(balance, abs=1e-10)
    net = s["flow"] - s["bypass"] - s["return_flow"] + s["makeup"] - s["relief"]
    swept = transmission.volume(q[0]) - transmission.volume(before[0])
    delta = s["pressure"] - start["pressure"][0]
    np.testing.assert_allclose(net / hz, swept + hydraulic.COMPLIANCE * delta, atol=1e-14)
    assert s["volume_error"] < 1e-14


@pytest.mark.parametrize("hz", [256, 512])
def test_overload_lift_and_contact(hz):
    from hma.world.batch import Batch

    w = Cycle(device="cpu", hydraulic=True, near_lift=True, hz=hz)
    m = w.model
    batch = Batch(m, 1)
    right = [m.geom(f"right_{i}").id for i in range(ROLLERS)]
    tracks = {m.geom(f"{s}_{i}").id for i in range(ROLLERS) for s in ("left", "right")}
    gpu = mj.MjData(m)
    events = np.zeros((2, 2))
    n = 12 * hz
    while not w.finished:
        batch.run(_block(w, n)[:, None, :])
        w.step(n)
        gpu.qpos[:] = batch.snapshot()[0][0]
        mj.mj_fwdPosition(m, gpu)
        for i, d in enumerate((w.data, gpu)):
            if not events[i, 0] and d.geom_xpos[right, 2].min() > RADIUS + 0.01:
                events[i, 0] = w.index / hz
            if not events[i, 1] and any(c.geom[1] not in tracks for c in d.contact):
                events[i, 1] = w.index / hz
        n = hz // 32
    assert 12 < events[1, 0] < events[1, 1] < 15
    np.testing.assert_allclose(events[1], events[0], atol=0.1)


def test_same_step_forces_validation_and_overflow():
    import warp as wp

    from hma.world.batch import Batch

    @wp.kernel
    def push(
        force: wp.array2d[float],
        calls: wp.array[int],
        pos: wp.array2d[wp.vec3],
        base: int,
        last: wp.array[float],
    ):
        calls[0] += 1
        force[0, 0] += 100000.0
        last[0] = pos[0, base][0]

    w = Cycle(device="cpu", hydraulic=True)

    class Terrain:
        def reset(self, mask):
            self.mask = mask

        def apply(self, d):
            wp.launch(push, 1, [d.qfrc_applied, calls, d.xpos, w.model.body("base").id, last])

    calls = wp.zeros(1, dtype=int, device="cuda:0")
    last = wp.zeros(1, dtype=float, device="cuda:0")
    terrain = Terrain()
    batch = Batch(w.model, 2, terrain=terrain)
    commands = np.repeat(_block(w, 1)[:, None, :], 2, axis=1)
    batch.run(commands)
    q, v, _, _ = batch.snapshot()
    assert v[0, 0] > v[1, 0] + 0.01
    batch.run(commands)
    assert calls.numpy()[0] == 2
    assert last.numpy()[0] == pytest.approx(q[0, 0])
    assert batch.d.qfrc_applied.numpy()[0, 0] == 100000
    mask = np.array([True, False])
    batch.reset(mask)
    np.testing.assert_array_equal(terrain.mask, mask)
    with pytest.raises(ValueError):
        batch.reset(np.ones(2))
    with pytest.raises(ValueError):
        batch.run(commands * np.nan)
    with pytest.raises(ValueError):
        batch.run(np.full((1, 2, 6, 2), 35e6), valves=True)
    batch.d.overflow.assign(np.array([0, 1], np.int32))
    with pytest.raises(RuntimeError, match="overflow"):
        batch.run(commands)


def test_a_launch_that_fails_half_way_waits_for_what_it_started(monkeypatch):
    import warp as wp

    from hma.world.batch import Batch

    world = Cycle(device="cpu", hydraulic=True)
    batch, fresh = Batch(world.model, 1), Batch(world.model, 1)
    commands = _block(world, 256)[:, None]
    waited, synchronize, empty_like = [], wp.synchronize_stream, wp.empty_like

    def full(*args, pinned=False, **kwargs):
        if pinned:
            raise MemoryError
        return empty_like(*args, **kwargs)

    def wait(stream):
        synchronize(stream)
        waited.append(stream)

    with monkeypatch.context() as patch, pytest.raises(MemoryError):
        patch.setattr(wp, "empty_like", full)
        patch.setattr(wp, "synchronize_stream", wait)
        batch.launch(commands)
    assert waited == [batch._stream] and not batch._running
    batch.reset()
    batch.run(commands)
    fresh.run(commands)
    for a, b, atol in zip(
        batch.snapshot()[:3], fresh.snapshot()[:3], (1e-3, 0.005, 100), strict=True
    ):
        np.testing.assert_allclose(a, b, atol=atol)
