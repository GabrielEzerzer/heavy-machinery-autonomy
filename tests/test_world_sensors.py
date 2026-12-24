"""Controller measurements from tracked MuJoCo states at 32 Hz."""

import numpy as np
import pytest

from hma.world.sensors import Sensors, observe, vector


@pytest.fixture
def state():
    q = np.zeros(21)
    q[3] = 1
    v = np.zeros(20)
    pressure = np.arange(12, dtype=float).reshape(6, 2) * 1e6
    return q, v, pressure


def test_ideal_packet_and_network_input(state):
    q, v, pressure = state
    q[7:11] = [np.pi, -0.5, 1, 0.75]
    q[11:] = [28, 29, 30, 31, 32, -5, -12, -9, -18, -16]
    v[3:10] = [0.1, 0.2, -0.3, 0.5, 0.3, 0.1, -0.2]
    v[10:] = [2, 3, 4, 5, 6, 0, -1, -2, -3, -4]
    sensors = Sensors(np.random.default_rng(42), ideal=True)
    obs = sensors.observe(0, *state)
    expected = {
        "joint": q[7:11],
        "track": [30, -12],
        "velocity": [0.5, 0.3, 0.1, -0.2, 4, -2],
        "pressure": pressure,
        "gyro": v[3:6],
        "specific_force": [0, 0, 9.81],
        "timestamp": [0],
    }
    assert obs.keys() == expected.keys()
    for name, value in expected.items():
        np.testing.assert_array_equal(obs[name], value)
        assert not any(np.shares_memory(obs[name], x) for x in state)
    x = vector(obs)
    assert x.dtype == np.float32
    np.testing.assert_allclose(
        x,
        np.r_[q[7:11] / np.pi, 1, -0.4, v[6:10], 1, -0.5, pressure.ravel() / 35e6, v[3:6], 0, 0, 1],
    )
    obs["timestamp"][:] = 99
    np.testing.assert_array_equal(vector(obs), x)


def test_body_imu_at_reset_under_acceleration_and_in_free_fall(state):
    q, v, _ = state
    sensors = Sensors(np.random.default_rng(1), ideal=True)
    q[3:7] = np.sqrt(0.5) * np.array([1, 1, 0, 0])
    v[:3] = [1, 3, -2]
    v[3:6] = [0.2, -0.5, 0.3]
    first = sensors.observe(0, *state)
    np.testing.assert_allclose(first["specific_force"], [0, 9.81, 0], atol=1e-12)
    np.testing.assert_array_equal(first["gyro"], v[3:6])
    v[:3] += np.array([1, 2, 3]) / 32
    second = sensors.observe(1, *state)
    np.testing.assert_array_equal(second["timestamp"], [1 / 32])
    np.testing.assert_allclose(second["specific_force"], [1, 12.81, -2])
    v[2] -= 9.81 / 32
    np.testing.assert_allclose(sensors.observe(2, *state)["specific_force"], 0, atol=1e-12)


def test_delayed_packets_own_their_data_and_replay_from_reset(state):
    q, v, pressure = state
    sensors = Sensors(np.random.default_rng(7))
    replay = Sensors(np.random.default_rng(7))
    first = sensors.observe(0, *state)
    expected = replay.observe(0, *state)
    for name, value in first.items():
        np.testing.assert_array_equal(value, expected[name])
        value.fill(999)
    q[7] = 1
    v[0] = 0.25
    pressure[:] = 20e6
    held = sensors.observe(1, *state)
    for name, value in held.items():
        np.testing.assert_array_equal(value, expected[name])
    replay.observe(1, *state)
    q[7] = -1
    v[0] = 0
    pressure[:] = 0
    delayed = sensors.observe(2, *state)
    repeated = replay.observe(2, *state)
    for name, value in delayed.items():
        np.testing.assert_array_equal(value, repeated[name])
    np.testing.assert_array_equal(delayed["timestamp"], [1 / 32])
    assert delayed["joint"][0] == pytest.approx(1, abs=0.01)
    np.testing.assert_allclose(delayed["specific_force"], [8, 0, 9.81], atol=0.3)
    np.testing.assert_allclose(delayed["pressure"], 20e6, atol=3e5)
    assert sensors.observe(3, *state)["joint"][0] == pytest.approx(-1, abs=0.01)


def test_seeded_offsets_noise_and_quantization_without_pose_or_speed(state):
    a, b, c = (Sensors(np.random.default_rng(seed)) for seed in (2, 2, 3))
    q, v, pressure = state
    pressure.fill(10e6)
    translated, moving = q.copy(), v.copy()
    translated[:3] = [1, 2, 3]
    moving[:3] = [1, 0, 0]
    readings = []
    for tick in range(32):
        obs = a.observe(tick, *state)
        other = c.observe(tick, *state)
        same = b.observe(tick, translated, moving, pressure)
        for key in obs:
            np.testing.assert_array_equal(obs[key], same[key])
        np.testing.assert_array_equal(obs["pressure"] % 10_000, 0)
        readings.append(obs["pressure"] - other["pressure"])
    differences = np.array(readings)
    assert np.std(differences, axis=0).min() > 0
    assert np.abs(differences.mean(axis=0)).max() > 50_000


@pytest.mark.parametrize("tick", [-1, 1, 0.0, False])
def test_bad_tick_or_state_does_not_consume_a_sample(state, tick):
    sensors = Sensors(np.random.default_rng(1))
    with pytest.raises(ValueError, match="tick"):
        sensors.observe(tick, *state)
    q, v, pressure = state
    with pytest.raises(ValueError):
        sensors.observe(0, q, v, pressure.ravel())
    with pytest.raises(ValueError):
        sensors.observe(0, q, v * np.nan, pressure)
    reference = Sensors(np.random.default_rng(1)).observe(0, *state)
    np.testing.assert_array_equal(vector(sensors.observe(0, *state)), vector(reference))
    with pytest.raises(ValueError, match="tick"):
        sensors.observe(0, *state)


@pytest.mark.parametrize("ideal", [False, True])
def test_batched_worlds_match_single_ones_and_a_refused_call_moves_no_clock(ideal):
    rng = np.random.default_rng(3)
    q, v = rng.normal(size=(6, 3, 21)), rng.normal(size=(6, 3, 20))
    q[:, :, 3:7] /= np.linalg.norm(q[:, :, 3:7], axis=2, keepdims=True)
    pressure = rng.uniform(-1e4, 35e6, (6, 3, 12))
    single, batch = (
        [Sensors(np.random.default_rng(i), ideal=ideal) for i in range(3)] for _ in "ab"
    )
    starts = [0, 2, 3]
    for t in range(6):
        live = [i for i in range(3) if t >= starts[i]]
        ticks = [t - starts[i] for i in live]
        bad = q[t, live].copy()
        bad[-1, 0] = np.nan
        with pytest.raises(ValueError, match="finite"):
            observe([batch[i] for i in live], ticks, bad, v[t, live], pressure[t, live])
        packets = observe(
            [batch[i] for i in live], ticks, q[t, live], v[t, live], pressure[t, live]
        )
        for i, tick, packet in zip(live, ticks, packets, strict=True):
            alone = single[i].observe(tick, q[t, i], v[t, i], pressure[t, i].reshape(6, 2))
            for name, value in alone.items():
                np.testing.assert_array_equal(packet[name], value)
