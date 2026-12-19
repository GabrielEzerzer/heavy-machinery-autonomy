"""Event checks for a loaded cycle. Compare trajectories only during the first second."""

import os

import glfw
import mujoco as mj
import numpy as np
import pytest

from hma.world.cycle import DURATION, Cycle
from hma.world.viewer import _Cycle


def _events(world, path):
    world.record(path)
    hz, m, d = world.hz, world.model, world.data
    assert world.finished and d.time == DURATION
    with np.load(path, allow_pickle=False) as archive:
        frames = archive["frames"]
    q = frames[:, : m.nq]
    v = frames[:, m.nq : m.nq + m.nv]
    ctrl = frames[1:, -m.nu :]
    assert np.isfinite(frames).all()
    assert m.body_mass.sum() == pytest.approx(12250)
    assert q[int(2.5 * hz), 0] > 1
    assert np.linalg.norm(v[4 * hz, :3]) < 0.01
    assert np.linalg.norm(v[-1, :3]) < 0.01
    assert np.degrees(q[-1, 7]) == pytest.approx(90, abs=2)
    assert np.max(np.abs(q[:, 1])) < 0.05
    assert np.max(np.abs(q[:, 2])) < 0.01
    loads = np.zeros(2)
    for i, contact in enumerate(d.contact):
        f = np.empty(6)
        mj.mj_contactForce(m, d, i, f)
        loads[int(contact.pos[1] < 0)] += abs(f[:3] @ contact.frame.reshape(3, 3)[:, 2])
    assert min(loads) > 0 and loads[0] > loads[1]
    assert loads.sum() == pytest.approx(12250 * 9.81, rel=0.01)
    replay = Cycle(replay=path)
    replay.step(12 * hz)
    high = replay.data.site("bucket_tip").xpos[2]
    replay.step(DURATION * hz)
    assert high - replay.data.site("bucket_tip").xpos[2] > 0.5
    np.testing.assert_array_equal(replay.data.qpos, d.qpos)
    np.testing.assert_array_equal(replay.data.ctrl, d.ctrl)
    np.testing.assert_allclose(replay.data.mocap_pos, d.mocap_pos, atol=1e-10)
    work = (v[1:, 6:] + v[:-1, 6:]) * (0.5 / hz) * ctrl
    assert work.clip(max=0).sum() < -1000
    assert work.clip(min=0).sum() > 10000
    braking = q[4 * hz, 0] - q[int(2.5 * hz), 0]
    assert 0 < braking < 0.5
    world.reset()
    np.testing.assert_array_equal(d.qpos, q[0])
    world.step(hz)
    np.testing.assert_allclose(d.qpos[:11], q[hz, :11], atol=1e-3)
    return q[0 : hz + 1 : hz // 256, :11], q[-1, 3:7], braking, work.clip(min=0).sum()


def _compare(actual, baseline):
    short, attitude, brake, work = actual
    ref, quat, distance, energy = baseline
    assert np.max(np.linalg.norm(short[:, :3] - ref[:, :3], axis=1)) < 0.02
    np.testing.assert_allclose(short[:, 7:], ref[:, 7:], atol=np.radians(1))
    assert abs(attitude @ quat) > np.cos(np.radians(1))
    assert brake == pytest.approx(distance, abs=0.05)
    assert work == pytest.approx(energy, rel=0.1)


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    path = tmp_path_factory.mktemp("cycle") / "cpu.npz"
    return _events(Cycle(device="cpu"), path), path


def test_timestep(reference, tmp_path):
    _compare(_events(Cycle(device="cpu", hz=512), tmp_path / "fine.npz"), reference[0])


@pytest.mark.skipif(os.environ.get("HMA_TEST_CUDA") != "1", reason="set HMA_TEST_CUDA=1")
@pytest.mark.parametrize("hz", [256, 512])
def test_device_cycle(reference, hz, tmp_path):
    world = Cycle(device="cuda:0", hz=hz)
    assert world._cuda.data.qpos.device.is_cuda
    _compare(_events(world, tmp_path / "cuda.npz"), reference[0])


def test_replay_controls_and_invalid_frames(reference, tmp_path):
    replay = Cycle(replay=reference[1])
    assert replay._cuda is None
    view = _Cycle(replay)
    replay.step(DURATION * replay.hz)
    view.advance(10)
    assert not view.playing and replay.finished
    view.command(glfw.KEY_SPACE)
    assert view.playing and replay.data.time == 0
    view.command(glfw.KEY_RIGHT)
    assert not view.playing and replay.index == 1
    invalid = tmp_path / "short.npz"
    np.savez(invalid, frames=replay.trace[:-1], payload_kg=250, hz=256)
    with pytest.raises(ValueError, match="recording"):
        Cycle(replay=invalid)
