import math
import pickle
from dataclasses import replace

import mujoco
import numpy as np
import pytest

from hma.hydraulics import NOMINAL, Hydraulics
from hma.machine import inverse_kinematics, load_scene
from hma.machine.contact import set_friction
from hma.machine.ground import Ground, apply_ground
from hma.machine.mass import GAUGE
from hma.machine.model import STEEL_FRICTION
from hma.train import footing
from hma.train.play import summary
from hma.train.scene import FRAME, PropScene
from hma.train.task import DEV_BASE, UNFILTERED, PropPath, TurnSettings, draw_turn_task
from hma.train.turn import (
    ACTIONS,
    HALF_GAUGE,
    TRACK_BAND_RANGE,
    TRACK_DEADBAND,
    TRACK_SPEED,
    TurnController,
    TurnScene,
    belt_share,
    track_command,
)

SEED = DEV_BASE + 3
VALVES = 4
SPREAD = 0.33


def run(scene, actions):
    seen = []
    for a in actions:
        obs, reward, done, info = scene.step(a)
        seen.append((obs.copy(), reward.copy(), done.copy()))
    return seen


def same(a, b):
    return all(np.array_equal(x, y) for p, q in zip(a, b, strict=True)
               for x, y in zip(p, q, strict=True))


def valve_noise(seed, shape):
    actions = np.random.default_rng(seed).uniform(-0.3, 0.3, (*shape, ACTIONS))
    actions[..., VALVES:] = 0.0
    return actions


def finish(scene, commands):
    while True:
        t = scene.k[0] * scene.period
        _, _, done, info = scene.step(commands(t))
        if done[0]:
            return info[0]


def test_zero_residual_is_the_scripted_turn_bit_for_bit():
    scene = TurnScene(1, "nominal")
    scene.reset(0, SEED)
    task = scene.tasks[0]
    decisions = int(task.turn_span[1] / scene.period) + 10
    run(scene, [np.zeros((1, ACTIONS))] * decisions)

    model = load_scene(1)
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_WARMSTART)
    data = mujoco.MjData(model)
    layer = Hydraulics(model, data, [NOMINAL])
    path = PropPath(task, footing.rear_pivot())
    apply_ground(model, 0, Ground())
    footing.park(model, 0)
    set_friction(model, 0, STEEL_FRICTION[0])
    layer.reset(0, scene.machines[0], inverse_kinematics(*path(0.0)))
    mujoco.mj_forward(model, data)
    controller = TurnController(task, footing.rear_pivot(), 10.0)
    turned = False
    for k in range(decisions):
        sensed = layer.observe()
        out = controller(k * 0.1, sensed.positions[0], sensed.pressures[0])
        turned |= bool(np.any(out[VALVES:] != 0.0))
        layer.act(out[None, :VALVES])
        data.ctrl[layer._travel[0]] = belt_share(out[VALVES:]) * TRACK_SPEED
        for _ in range(layer.steps_per_decision):
            layer.step()
    assert turned
    assert np.array_equal(data.qpos, scene.data.qpos)
    assert np.array_equal(layer.chamber_pressures(), scene.layer.chamber_pressures())


def test_same_seed_gives_the_same_turning_episode_bit_for_bit():
    actions = valve_noise(2, (40, 2))
    episodes = []
    for _ in range(2):
        scene = TurnScene(2, "machines")
        scene.reset(0, SEED)
        scene.reset(1, SEED + 1)
        episodes.append(run(scene, actions))
    assert same(*episodes)


def test_a_restored_scene_carries_the_drawn_track_bands():
    scene = TurnScene(2, "machines")
    scene.reset(0, SEED)
    scene.reset(1, SEED + 2)
    saved = pickle.loads(pickle.dumps(scene.snapshot()))
    other = TurnScene(2, "machines")
    other.reset(0, 11)
    other.reset(1, 12)
    assert not np.array_equal(scene.track_band, other.track_band)
    other.restore(saved)
    assert np.array_equal(scene.track_band, other.track_band)


@pytest.mark.parametrize("settings", [TurnSettings(), replace(TurnSettings(), fused_heading=True)])
def test_save_restore_and_replay_mid_turn_is_bit_for_bit(settings):
    scene = TurnScene(2, "nominal", settings=settings)
    scene.reset(0, SEED)
    scene.reset(1, SEED + 2)
    start = int(min(task.turn_span[0] for task in scene.tasks) / scene.period) + 5
    actions = valve_noise(3, (start + 30, 2)) * 0.2
    run(scene, actions[:start])
    assert scene.turn_started.any()
    assert scene.smooth.shape == (2, ACTIONS) and np.all(scene.smooth[:, :VALVES] != 0.0)
    saved = pickle.loads(pickle.dumps(scene.snapshot()))
    straight = run(scene, actions[start:])
    other = TurnScene(2, "nominal", settings=settings)
    other.reset(0, 11)
    other.reset(1, 12)
    run(other, actions[:5])
    other.restore(saved)
    assert same(straight, run(other, actions[start:]))
    assert np.array_equal(scene.data.qpos, other.data.qpos)
    assert np.array_equal(scene.heading_est, other.heading_est)
    assert np.array_equal(scene.turn_slide, other.turn_slide)
    assert np.array_equal(scene.smooth, other.smooth)



def test_save_restore_and_replay_after_the_turn_with_the_heading_held_is_bit_for_bit():
    hold = replace(TurnSettings(), hold_heading=True)
    scene = TurnScene(2, "nominal", settings=hold)
    scene.reset(0, SEED)
    scene.reset(1, SEED + 2)
    start = int(max(task.turn_span[1] for task in scene.tasks) / scene.period) + 3
    actions = valve_noise(4, (start + 20, 2)) * 0.2
    run(scene, actions[:start])
    assert np.all(scene.turn_heading != 0.0)
    saved = pickle.loads(pickle.dumps(scene.snapshot()))
    straight = run(scene, actions[start:])
    other = TurnScene(2, "nominal", settings=hold)
    other.reset(0, 11)
    other.reset(1, 12)
    run(other, actions[:5])
    other.restore(saved)
    assert same(straight, run(other, actions[start:]))
    assert np.array_equal(scene.turn_heading, other.turn_heading)

def test_resetting_one_machine_leaves_its_turning_neighbour_bit_for_bit():
    decisions = 150
    actions = valve_noise(1, (decisions, 2))

    def neighbour(reset_other):
        scene = TurnScene(2, "nominal")
        scene.reset(0, SEED)
        scene.reset(1, SEED + 1)
        seen = []
        for k, a in enumerate(actions):
            if reset_other and k and k % 6 == 0:
                scene.reset(1, 555 + k)
            obs, reward, done, _ = scene.step(a)
            for i in np.flatnonzero(done):
                scene.reset(i, 900 + i)
            seen.append((obs[:1].copy(), reward[:1].copy()))
        return seen, scene.layer.redos, scene.turn_started[0]

    alone, _, turned = neighbour(False)
    disturbed, redos, _ = neighbour(True)
    assert turned
    assert same(alone, disturbed)
    assert redos > 0


def spin(scene):
    task = scene.tasks[0]

    def commands(t):
        out = np.zeros((1, ACTIONS))
        start, end = task.turn_span
        if start <= t < end:
            out[0, VALVES:] = scene.controllers[0](t, np.zeros(4), np.zeros((4, 2)))[VALVES:]
        return out

    return commands


def test_a_track_command_inside_the_dead_band_leaves_the_belt_braked():
    scene = TurnScene(1, "nominal", "direct")
    scene.reset(0, SEED)
    edge = 1e-9
    for sign in (1.0, -1.0):
        for command, speed in ((TRACK_DEADBAND - edge, 0.0), (TRACK_DEADBAND, 0.0),
                               (TRACK_DEADBAND + edge, edge / (1.0 - TRACK_DEADBAND)),
                               (1.0, 1.0)):
            out = np.zeros((1, ACTIONS))
            out[0, VALVES:] = sign * command
            scene._send(out)
            assert np.allclose(scene.data.ctrl[scene._travel[0]], sign * speed * TRACK_SPEED,
                               rtol=0.0, atol=1e-15)
    assert belt_share(np.array([1.0, -1.0])).tolist() == [1.0, -1.0]
    out = np.zeros((1, ACTIONS))
    out[0, VALVES:] = (0.37, -0.37)
    scene._send(out)
    assert np.allclose(scene.data.ctrl[scene._travel[0]], (0.09, -0.09), rtol=0.0, atol=1e-15)


def test_drawn_machines_draw_a_dead_band_for_each_track():
    seeds = range(DEV_BASE, DEV_BASE + 32)
    scene = TurnScene(1, "machines")
    again = TurnScene(1, "machines")
    nominal = TurnScene(1, "nominal")
    bands = []
    for seed in seeds:
        scene.reset(0, seed)
        again.reset(0, seed)
        nominal.reset(0, seed)
        assert np.array_equal(scene.track_band, again.track_band)
        assert scene.track_band[0, 0] != scene.track_band[0, 1]
        assert nominal.track_band.tolist() == [[TRACK_DEADBAND, TRACK_DEADBAND]]
        bands.append(scene.track_band[0].copy())
    bands = np.array(bands)
    low, high = TRACK_BAND_RANGE
    assert np.all((bands >= low) & (bands < high))
    assert len(np.unique(bands[:, 0])) == len(seeds) == len(np.unique(bands[:, 1]))
    assert bands.min() < low + 0.02 and bands.max() > high - 0.02


def test_the_dead_band_draw_leaves_the_machine_task_and_imu_draws_alone():
    turning = TurnScene(1, "machines")
    propping = PropScene(1, "machines")
    for seed in (SEED, DEV_BASE + 40):
        turning.reset(0, seed)
        propping.reset(0, seed)
        task = draw_turn_task(seed, TurnSettings(), footing.rear_pivot(), turning.period)
        assert pickle.dumps(turning.tasks[0]) == pickle.dumps(task)
        assert pickle.dumps(turning.machines[0]) == pickle.dumps(propping.machines[0])
        assert np.array_equal(turning.gyro_bias, propping.gyro_bias)
        assert np.array_equal(turning.accel_bias, propping.accel_bias)
        assert (turning._imu_rngs[0].bit_generator.state
                == propping._imu_rngs[0].bit_generator.state)


def test_each_track_answers_through_its_own_dead_band():
    scene = TurnScene(2, "machines", "direct")
    scene.reset(0, SEED)
    scene.reset(1, SEED + 1)
    bands = scene.track_band.copy()
    narrow, wide = bands[0].min(), bands[0].max()
    assert wide - narrow > 0.02
    command = (narrow + wide) / 2
    out = np.zeros((2, ACTIONS))
    out[0, VALVES:] = command
    scene._send(out)
    belts = scene.data.ctrl[scene._travel[0]]
    moved = belts[np.argmin(bands[0])]
    assert np.isclose(moved, (command - narrow) / (1.0 - narrow) * TRACK_SPEED, rtol=0.0,
                      atol=1e-15)
    assert moved > 0.0 and belts[np.argmax(bands[0])] == 0.0
    for command in np.linspace(-1.0, 1.0, 41):
        out = np.full((2, ACTIONS), command)
        scene._send(out)
        expected = np.sign(command) * np.maximum(abs(command) - bands, 0.0) / (1.0 - bands)
        assert np.allclose(scene.data.ctrl[scene._travel], expected * TRACK_SPEED, rtol=0.0,
                           atol=1e-15)


def test_the_baseline_asks_for_the_same_belt_speeds_as_without_a_dead_band():
    turned = 0
    for seed in range(DEV_BASE, DEV_BASE + 16):
        task = draw_turn_task(seed, TurnSettings(), footing.rear_pivot(), 0.1)
        controller = TurnController(task, footing.rear_pivot(), 10.0)
        start, end = task.turn_span
        for t in np.arange(start - 1.0, end + 1.0, 0.05):
            out = controller(t, np.zeros(VALVES), np.zeros((VALVES, 2)))
            belts = np.zeros(2)
            if start <= t < end:
                rate = task.heading_rate(t)
                forward = controller.reach * abs(task.heading_at(t)) * abs(rate)
                belts = np.clip(np.array([forward - rate * HALF_GAUGE,
                                          forward + rate * HALF_GAUGE]) / TRACK_SPEED, -1.0, 1.0)
                turned += bool(np.any(belts != 0.0))
            assert np.allclose(belt_share(out[VALVES:]), belts, rtol=0.0, atol=1e-15)
    assert turned
    scene = TurnScene(1, "nominal")
    scene.reset(0, DEV_BASE)
    assert scene.track_band.tolist() == [[TRACK_DEADBAND, TRACK_DEADBAND]]


def test_a_direct_track_command_inside_the_dead_band_is_observed_and_charged():
    def first(track):
        scene = TurnScene(1, "nominal", "direct")
        scene.reset(0, SEED)
        actions = scene.baseline()
        assert np.all(actions[0, VALVES:] == 0.0)
        actions[0, VALVES:] = (track, -track)
        obs, reward, _, _ = scene.step(actions)
        assert np.all(scene.data.ctrl[scene._travel[0]] == 0.0)
        return scene, obs[0].reshape(-1, scene.frame)[-1, FRAME:FRAME + 2], reward[0]

    still, seen, paid = first(0.0)
    inside, sent, charged = first(0.05)
    assert seen.tolist() == [0.0, 0.0] and sent.tolist() == [0.05, -0.05]
    assert np.array_equal(inside.data.qpos, still.data.qpos)
    change = TurnSettings().weights["change"]
    assert np.isclose(paid - charged, change * 0.1 / ACTIONS / 2.0, rtol=1e-9, atol=0.0)


def test_a_residual_correction_mid_turn_meets_the_dead_band_on_the_sum():
    settings = replace(TurnSettings(), smoothing=UNFILTERED)
    task = draw_turn_task(SEED, settings, footing.rear_pivot(), 0.1)
    script = TurnController(task, footing.rear_pivot(), 10.0)
    start, end = task.turn_span
    k = int(math.ceil(start / 0.1))
    while not np.all(np.abs(script(k * 0.1, np.zeros(4), np.zeros((4, 2)))[VALVES:]) > 0.15):
        k += 1
    assert k * 0.1 < end
    planned = script(k * 0.1, np.zeros(4), np.zeros((4, 2)))[VALVES:]
    assert np.all(np.abs(planned) < 0.3)

    def belts(correction):
        scene = TurnScene(1, "nominal", "residual", settings)
        scene.reset(0, SEED)
        for _ in range(k):
            scene.step(np.zeros((1, ACTIONS)))
        actions = np.zeros((1, ACTIONS))
        actions[0, VALVES:] = correction / settings.scale
        scene.step(actions)
        assert np.allclose(scene.sent[0, VALVES:], planned + correction, rtol=0.0, atol=1e-12)
        return scene.data.ctrl[scene._travel[0]].copy()

    alone = belts(np.zeros(2))
    assert np.allclose(alone, belt_share(planned) * TRACK_SPEED, rtol=0.0, atol=1e-12)
    against = belts(np.array([-planned[0] + np.sign(planned[0]) * 0.05, 0.0]))
    assert against[0] == 0.0 and against[1] == alone[1]
    boost = np.sign(planned) * 0.05
    faster = belts(boost)
    assert np.allclose(faster - alone, boost * TRACK_SPEED / (1.0 - TRACK_DEADBAND), rtol=0.0,
                       atol=1e-12)


def test_a_residual_track_correction_inside_the_dead_band_leaves_the_belts_braked():
    decisions = 30

    def drive(track):
        scene = TurnScene(1, "nominal")
        scene.reset(0, SEED)
        assert decisions * scene.period < scene.tasks[0].turn_span[0]
        actions = np.zeros((1, ACTIONS))
        actions[0, VALVES:] = (track, -track)
        braked = True
        for _ in range(decisions):
            scene.step(actions)
            braked &= bool(np.all(scene.data.ctrl[scene._travel[0]] == 0.0))
        return scene, braked

    still, _ = drive(0.0)
    inside, braked = drive(0.99 * TRACK_DEADBAND / TurnSettings().scale)
    assert braked
    assert np.array_equal(inside.data.qpos, still.data.qpos)
    outside, braked = drive(1.2 * TRACK_DEADBAND / TurnSettings().scale)
    assert not braked
    assert outside.stray_distance[0] > 100 * still.stray_distance[0]


def test_a_spin_turn_with_the_bucket_in_the_air_fails_and_ends_as_stray():
    scene = TurnScene(1, "nominal", "direct")
    scene.reset(0, SEED)
    info = finish(scene, spin(scene))
    assert info["cause"] == "stray"
    assert not info["passed"]

    no_ends = replace(TurnSettings(), stray_end=math.inf, slide_limit=math.inf, overshoot=math.inf)
    blind = TurnScene(1, "nominal", "direct", no_ends)
    blind.reset(0, SEED)
    info = finish(blind, spin(blind))
    reasons = blind.reasons(info)
    assert info["cause"] is None
    assert abs(info["heading"]) > math.radians(2.0)
    assert info["hold_share"] == 0.0
    assert not info["passed"]
    assert any(reason.startswith("hold share") for reason in reasons)
    assert any(reason.startswith("bucket slid") for reason in reasons)
    assert any(reason.startswith("tracks travelled") for reason in reasons)
    assert summary("spin", info, blind).startswith("spin: fail (hold share")


def test_a_failed_propping_episode_prints_its_reasons():
    scene = PropScene(1, "nominal", "direct")
    scene.reset(0, DEV_BASE)
    info = finish(scene, lambda t: np.array([[0.0, 1.0, 0.0, 0.0]]))
    assert info["cause"] == "tilt"
    assert summary("pushed", info, scene).startswith("pushed: fail (early end: tilt")


def test_a_turn_on_the_swing_alone_is_not_counted_as_a_turn_of_the_belts():
    scene = TurnScene(1, "nominal", "direct")
    scene.reset(0, DEV_BASE)
    task = scene.tasks[0]
    start, end = task.turn_span

    def commands(t):
        out = scene.baseline()
        if start <= t < end:
            out[0, VALVES:] = 0.0
            out[0, 0] = -math.copysign(1.0, task.heading)
        return out

    info = finish(scene, commands)
    assert abs(info["heading"]) > math.radians(5.0)
    assert abs(info["belt_heading"]) < math.radians(0.1)
    assert not info["passed"]
    assert any(reason.startswith("heading more than") for reason in scene.reasons(info))


def test_a_turn_held_back_until_the_ramp_down_fails():
    scene = TurnScene(1, "nominal", "direct")
    scene.reset(0, SEED)
    start, end = scene.tasks[0].turn_span
    controller = scene.controllers[0]

    def commands(t):
        out = scene.baseline()
        if start <= t < end:
            out[0, 0] = 0.0
            out[0, VALVES:] = 0.0
        elif t >= end:
            late = controller(t - (end - start), np.zeros(4), np.zeros((4, 2)))
            out[0, 0] = late[0] if t < 2 * end - start else out[0, 0]
            out[0, VALVES:] = late[VALVES:]
        return out

    info = finish(scene, commands)
    assert info["turn_slide"] < scene.settings.turn_slide
    assert info["cause"] == "stray"
    assert not info["passed"]


def test_the_belt_rule_reads_the_drive_wheels_not_the_track_commands():
    scene = TurnScene(1, "nominal", "direct")
    scene.reset(0, DEV_BASE)
    task = scene.tasks[0]
    start, end = task.turn_span
    sign = math.copysign(1.0, task.heading)
    commanded = 0.0

    def commands(t):
        nonlocal commanded
        out = scene.baseline()
        if start <= t < end:
            out[0, 0] = 0.0
            out[0, VALVES:] = (-sign, sign)
        belts = belt_share(out[0, VALVES:]) * TRACK_SPEED
        commanded += scene.period * (belts[1] - belts[0]) / GAUGE
        return out

    info = finish(scene, commands)
    assert abs(info["belt_heading"] - commanded) > math.radians(1.0)
    assert not info["passed"]


def test_random_residual_commands_survive_the_rest_and_place_phases():
    scene = TurnScene(1, "nominal")
    scene.reset(0, DEV_BASE)
    rng = np.random.default_rng(7)
    start = scene.tasks[0].turn_span[0]
    while scene.k[0] * scene.period < start:
        _, _, done, info = scene.step(rng.normal(0.0, SPREAD, (1, ACTIONS)))
        assert not done[0], info[0]


def test_driving_both_tracks_forward_after_set_down_fails():
    def drive(scene):
        centre = scene.tasks[0].recentre_span[0]

        def commands(t):
            out = scene.baseline()
            if t >= centre:
                out[0, VALVES:] = 1.0
            return out

        return commands

    scene = TurnScene(1, "nominal", "direct")
    scene.reset(0, SEED)
    info = finish(scene, drive(scene))
    assert info["cause"] == "stray"
    assert not info["passed"]
    blind = TurnScene(1, "nominal", "direct", replace(TurnSettings(), stray_end=math.inf))
    blind.reset(0, SEED)
    info = finish(blind, drive(blind))
    assert info["cause"] is None and info["stray_travel"] > 1.0
    assert not info["passed"]
    assert any(reason.startswith("tracks travelled") for reason in blind.reasons(info))


def test_shuffling_the_tracks_back_and_forth_after_set_down_fails():
    scene = TurnScene(1, "nominal", "direct")
    scene.reset(0, SEED)
    start = scene.tasks[0].recentre_span[0] + 3.0

    def commands(t):
        out = scene.baseline()
        if start <= t < start + 2.0:
            share = 0.3 if int((t - start) / 0.2 + 1e-9) % 2 == 0 else -0.3
            out[0, VALVES:] = track_command(share)
        return out

    info = finish(scene, commands)
    reasons = scene.reasons(info)
    assert info["cause"] is None
    assert info["stray_travel"] < TurnSettings().stray_pass
    assert info["stray_distance"] > TurnSettings().distance_pass
    assert not info["passed"]
    assert any(reason.startswith("tracks covered") for reason in reasons)


def test_turning_observations_stay_finite_and_in_bounds_under_random_actions():
    scene = TurnScene(2, "machines", "direct")
    seen = [scene.reset(0, SEED), scene.reset(1, SEED + 1)]
    rng = np.random.default_rng(5)
    for k in range(120):
        obs, _, done, _ = scene.step(rng.uniform(-1.0, 1.0, (2, ACTIONS)))
        seen += list(obs)
        for i in np.flatnonzero(done):
            seen.append(scene.reset(i, SEED + 10 + k))
    seen = np.array(seen)
    assert np.all(np.isfinite(seen))
    assert np.all((seen >= TurnScene.obs_low) & (seen <= TurnScene.obs_high))


@pytest.mark.parametrize(("settings", "cause"), [
    (TurnSettings(), "slide"), (replace(TurnSettings(), slide_limit=math.inf), "stray")])
def test_losing_the_prop_mid_turn_ends_the_episode(settings, cause):
    scene = TurnScene(1, "nominal", "direct", settings)
    scene.reset(0, SEED)
    start, end = scene.tasks[0].turn_span

    def commands(t):
        out = scene.baseline()
        if t >= start + 1.0:
            out[0, 1] = -1.0
        return out

    info = finish(scene, commands)
    assert info["cause"] == cause
    assert not info["passed"]
    assert start + 1.0 < scene.k[0] * scene.period < end


def test_the_scripted_turn_passes_on_a_nominal_seed():
    scene = TurnScene(1, "nominal")
    scene.reset(0, SEED)
    info = finish(scene, lambda t: np.zeros((1, ACTIONS)))
    assert info["passed"], scene.reasons(info)
    assert abs(info["heading_error"]) < math.radians(1.5)
    assert abs(info["heading"] - info["belt_heading"]) < math.radians(0.5)
    assert info["stray_distance"] < TurnSettings().distance_pass / 10


def test_the_turn_refuses_rough_ground_and_keeps_the_prop_spaces():
    with pytest.raises(ValueError, match="level ground"):
        TurnScene(1, "ground")
    assert PropScene.actions == VALVES and TurnScene.actions == ACTIONS
    assert TurnScene.frame > PropScene.frame
    assert TurnScene.obs_low.shape == TurnScene.obs_high.shape


def test_a_checkpoint_keeps_its_task_and_old_checkpoints_read_as_propping():
    from argparse import Namespace

    from hma.train.__main__ import pick_task

    assert pick_task(Namespace(task=None, rung="nominal"), {}) == "prop"
    assert pick_task(Namespace(task=None, rung="nominal"), {"task": "turn"}) == "turn"
    assert pick_task(Namespace(task="turn", rung="machines")) == "turn"
    with pytest.raises(SystemExit, match="trained on the prop task"):
        pick_task(Namespace(task="turn", rung="nominal"), {})
    with pytest.raises(SystemExit, match="level ground"):
        pick_task(Namespace(task="turn", rung="ground"))


def test_a_checkpoint_without_a_filter_constant_reads_as_unfiltered(tmp_path):
    import json

    from hma.train.evaluate import read_config
    from hma.train.task import UNFILTERED, Settings

    path = tmp_path / "config.json"
    path.write_text(json.dumps({"mode": "residual", "scale": 0.3}), encoding="utf-8")
    assert read_config(tmp_path)["smoothing"] == UNFILTERED == 1.0
    path.write_text(json.dumps({"scale": 0.3, "smoothing": 0.28}), encoding="utf-8")
    assert read_config(tmp_path)["smoothing"] == 0.28 == Settings().smoothing
    assert TurnSettings().smoothing == Settings().smoothing
    assert TurnSettings().wait == 0.0 and TurnSettings().ramp_down == (4.0, 6.0)


def test_score_and_play_run_a_checkpoint_without_a_filter_constant_unfiltered(tmp_path,
                                                                              monkeypatch):
    import json
    from argparse import Namespace

    from hma.train import evaluate, play
    from hma.train.__main__ import score
    from hma.train.task import UNFILTERED

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    config = checkpoint / "config.json"
    config.write_text(json.dumps({"mode": "residual", "scale": 0.3}), encoding="utf-8")
    seen = []

    def fake_score(rung, mode, seeds, machines, procs, path, settings=None, task="prop",
                   held_out=False):
        seen.append(settings)
        return []

    def fake_watch(rung, seed, policy=None, mode="residual", settings=None, task=None,
                   kind="prop", briefing=None):
        seen.append(settings)
        return []

    monkeypatch.setattr(evaluate, "score", fake_score)
    monkeypatch.setattr(evaluate, "write", lambda rows, out, name, note="": config)
    monkeypatch.setattr(evaluate, "load_policy", lambda path: None)
    monkeypatch.setattr(play, "watch", fake_watch)
    score(Namespace(checkpoint=str(checkpoint), task=None, rung="nominal",
                    out=str(tmp_path / "out"), dev_size=1, held_out=None, held_out_from=None,
                    machines=1, procs=1, calibrated_base=False))
    play.watch_checkpoint("nominal", SEED, str(checkpoint))
    assert [s.smoothing for s in seen if s is not None] == [UNFILTERED, UNFILTERED]
