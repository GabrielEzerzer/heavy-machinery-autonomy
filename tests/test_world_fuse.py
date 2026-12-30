"""Joining a step's launches changes no bit of what a digging and driving machine does."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import numpy as np
import pytest

from hma.world.scenario import Scenario

pytestmark = pytest.mark.cuda

DUG = np.radians([0, 5, 95, 40])


def _worlds():
    from hma.world.worlds import Worlds

    worlds = Worlds(2, device="cuda:0", horizon=64, dx=0.1, hz=256, material="sand")
    worlds.reset({i: Scenario(seed=i, material="sand") for i in range(2)})
    return worlds._batch


def _state(batch):
    t, d = batch.terrain, batch.d
    arrays = [d.qpos, d.qvel, d.qacc, d.ctrl, d.qfrc_applied, d.efc.force, d.solver_niter]
    arrays += [t.height, t.compaction, t.wrench, t.tool.inventory, t.shell.stored, t.tracks.history]
    return [a.numpy() for a in (*arrays, batch.oil)]


def test_joined_launches_change_no_bit(monkeypatch):
    joined, separate = _worlds(), _worlds()
    monkeypatch.setattr(separate, "_joined", nullcontext, raising=False)
    ready = joined.model.key_qpos[0, 7:11]
    for tick in range(40):
        commands = np.zeros((16, 2, 6))
        commands[:, 0, :4] = ready + min(1, tick / 25) * (DUG - ready)
        commands[:, 1, :4] = ready
        commands[:, 1, 4:] = 0.4, 0.28
        for batch in (joined, separate):
            batch.advance(commands)
        for a, b in zip(_state(joined), _state(separate), strict=True):
            np.testing.assert_array_equal(a, b)
    assert joined.terrain.tool.inventory.numpy()[0, 0] > 0


def test_only_the_recording_thread_is_joined():
    import warp as wp

    from hma.world.fuse import Fused

    ours, theirs = (wp.zeros((2, 3), dtype=float, device="cuda:0") for _ in range(2))
    with ThreadPoolExecutor(1) as other, wp.ScopedDevice("cuda:0"), Fused(2):
        ours.fill_(1.0)
        other.submit(theirs.fill_, 2.0).result()
        assert (other.submit(theirs.numpy).result() == 2).all()
        assert (other.submit(ours.numpy).result() == 0).all()
    assert (ours.numpy() == 1).all()


def test_a_tiled_kernel_wider_than_a_warp_keeps_its_own_block():
    import warp as wp

    from hma.world.fuse import Fused

    @wp.kernel
    def lanes(out: wp.array[int]):
        w, lane = wp.tid()
        wp.atomic_add(out, w, 1000 * wp.block_dim() + lane)

    out = wp.zeros(2, dtype=int, device="cuda:0")
    with wp.ScopedDevice("cuda:0"), Fused(2, warps=4):
        wp.launch_tiled(lanes, dim=2, inputs=[out], block_dim=64)
    assert (out.numpy() == 64 * 64_000 + 63 * 32).all()


def test_a_tiled_kernel_with_parts_keeps_every_part():
    import warp as wp

    from hma.world.fuse import Fused

    @wp.kernel
    def parts(out: wp.array[int]):
        w, part, lane = wp.tid()
        wp.atomic_add(out, w, 100 * part + lane)

    out = wp.zeros(2, dtype=int, device="cuda:0")
    with wp.ScopedDevice("cuda:0"), Fused(2, warps=4):
        wp.launch_tiled(parts, dim=(2, 3), inputs=[out], block_dim=32)
    assert (out.numpy() == 32 * 300 + 3 * 496).all()


def test_a_kernel_used_twice_keeps_both_sets_of_arrays():
    import warp as wp

    from hma.world.fuse import Fused

    @wp.kernel
    def double(source: wp.array2d[float], out: wp.array2d[float]):
        w, i = wp.tid()
        out[w, i] = 2.0 * source[w, i]

    first, second = (np.arange(6, dtype=np.float32).reshape(2, 3) + 10 * k for k in range(1, 3))
    a, b = (wp.array(x, dtype=float, device="cuda:0") for x in (first, second))
    c, d = wp.empty_like(a), wp.empty_like(b)
    with wp.ScopedDevice("cuda:0"), Fused(2, warps=4):
        wp.launch(double, (2, 3), [a, c])
        wp.launch(double, (2, 3), [b, d])
        wp.launch(double, (2, 3), [c, a])
    np.testing.assert_array_equal(c.numpy(), 2 * first)
    np.testing.assert_array_equal(d.numpy(), 2 * second)
    np.testing.assert_array_equal(a.numpy(), 4 * first)
