import json
import os
import sys

import numpy as np
import pytest

from hma.world import scoring
from hma.world.faults import MachineFault
from hma.world.scenario import Scenario
from hma.world.sensors import vector
from hma.world.verify import verify

pytest.importorskip("warp")

from hma.world.experiment import main, run
from hma.world.trials import Trials, _binding, _check, _identity, _read_inputs, read_inputs


@pytest.fixture(scope="module")
def recorded_trial(tmp_path_factory):
    path = tmp_path_factory.mktemp("replay") / "trace.npz"
    job = Scenario(19, "validation")
    env = Trials(dx=0.1)
    run(env, [job], job.commands()[:1, None], record=True)
    env.save_inputs(path)
    with np.load(path) as data:
        return dict(data)


def test_replay_reports_whether_states_were_compared(recorded_trial, tmp_path, monkeypatch, capsys):
    path = tmp_path / "trial.npz"
    monkeypatch.setattr(sys, "argv", ["experiment", str(path), "--replay"])
    job = Scenario(19, "validation")
    env = Trials(dx=0.1)
    run(env, [job], job.commands()[:1, None])
    env.save_inputs(path)
    capsys.readouterr()

    def replay(compared, comparison="same", status="scored"):
        main()
        report = json.loads(capsys.readouterr().out)
        assert report["decisions"] == 1
        assert report["results_source"] == "command_rerun"
        assert report["scoring"]["comparison"] == comparison
        assert report["scoring"]["current"] == scoring.rule()
        assert report["original_attempt"] == dict(scope="batch", status=status, reason=None)
        assert not report["results"][0]["complete"]
        assert report["trace_compared"] is compared
        if compared:
            assert report["first_different_channel"] is None
        else:
            assert "first_different_channel" not in report
        return report

    replay(False)
    with monkeypatch.context() as change:
        change.setattr(scoring, "MAX_OFF_TARGET", 0.0)
        other = replay(False, "different")
    assert other["scoring"]["recorded"] == scoring.rule()
    with np.load(path) as data:
        commands = dict(data)
    config = json.loads(commands["config"].item())
    config["schema"] = 2
    del config["original_attempt"], config["input_sha256"], config["scoring"], config["trace"]
    config["input_sha256"] = _binding(config, commands["actions"], commands["claims"])
    np.savez(path, **dict(commands, config=json.dumps(config)))
    replay(False, "unknown", "unknown")
    np.savez(path, **recorded_trial)
    replay(True)
    with monkeypatch.context() as change:
        change.setattr(scoring, "RULE_ID", "changed")
        replay(True, "different")
    np.savez(path, **{k: v for k, v in recorded_trial.items() if "_cut_" not in k})
    with pytest.raises(SystemExit):
        main()
    assert "w0_cut_kg" in capsys.readouterr().err
    np.savez(path, **dict(recorded_trial, device="cuda:0"))
    replay(False)
    np.savez(path, **{k: v for k, v in recorded_trial.items() if k != "signals"})
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 1
    assert "signals" in capsys.readouterr().err


def test_rescore_identifies_changed_limits_even_when_verdict_agrees(tmp_path, monkeypatch):
    path = tmp_path / "scored.npz"
    job = Scenario(19, "validation")
    env = Trials(dx=0.1)
    env.reset([job], record=True)
    (original,) = env.finish(claimed=[True])
    rule = scoring.rule()
    assert rule["limits"].keys() == rule["units"].keys()
    assert rule["units"]["max_off_target"] == "fraction of requested volume"
    assert rule["units"]["grade_tolerance_m"] == "m"
    assert rule["limits"]["max_off_target"] == job.specification()["max_off_target"]
    with monkeypatch.context() as change:
        change.setattr(scoring, "MAX_OFF_TARGET", 0.0)
        env.save_inputs(path)
        report = verify(path)
        assert report["scoring"] == dict(
            recorded=rule, current=scoring.rule(), comparison="different"
        )
    control = verify(path)
    assert control["scoring"] == dict(recorded=rule, current=rule, comparison="same")
    assert control["failures"] == report["failures"] == []
    assert report["monitor_source"] == "recording" and report["result_source"] == "rescore"
    assert control["monitor"] == report["monitor"] == original
    assert control["result"] == report["result"] and report["result"]["false_finish"]


def test_scoring_is_bound_to_inputs_and_unknown_on_legacy_traces(
    recorded_trial, tmp_path, monkeypatch, capsys
):
    path = tmp_path / "trial.npz"
    config = json.loads(recorded_trial["config"].item())
    config["scoring"]["limits"]["max_off_target"] = 0.0
    np.savez(path, **dict(recorded_trial, config=json.dumps(config)))
    with pytest.raises(ValueError, match="Invalid trial inputs"):
        read_inputs(path)
    del config["input_sha256"], config["scoring"]["units"]["max_off_target"]
    config["input_sha256"] = _binding(config, recorded_trial["actions"], recorded_trial["claims"])
    np.savez(path, **dict(recorded_trial, config=json.dumps(config)))
    with pytest.raises(ValueError, match="Invalid recorded scoring rule"):
        read_inputs(path)
    config["schema"] = 2
    del config["scoring"], config["input_sha256"], config["trace"], config["original_attempt"]
    config["input_sha256"] = _binding(config, recorded_trial["actions"], recorded_trial["claims"])
    np.savez(path, **dict(recorded_trial, config=json.dumps(config)))
    unknown = dict(recorded=None, current=scoring.rule(), comparison="unknown")
    report = verify(path)
    assert report["failures"] == [] and report["scoring"] == unknown
    monkeypatch.setattr(sys, "argv", ["experiment", str(path), "--replay"])
    capsys.readouterr()
    main()
    rerun = json.loads(capsys.readouterr().out)
    assert rerun["trace_compared"] and rerun["first_different_channel"] is None
    assert rerun["scoring"] == unknown


def test_original_batch_survives_successful_command_replay(tmp_path, monkeypatch, capsys):
    env = Trials(dx=0.1)
    job = Scenario(83, "validation")
    actions = job.commands()[:1, None]

    def replay(status, reason):
        path = tmp_path / f"{status}.npz"
        env.close()
        env.save_inputs(path)
        np.testing.assert_array_equal(read_inputs(path)[2], actions)
        monkeypatch.setattr(sys, "argv", ["experiment", str(path), "--replay"])
        capsys.readouterr()
        main()
        report = json.loads(capsys.readouterr().out)
        assert report["original_attempt"] == dict(scope="batch", status=status, reason=reason)
        assert report["decisions"] == 1 and not report["trace_compared"]
        return report["results"]

    run(env, [job], actions)
    scored = replay("scored", None)
    env.reset([job], record=True)
    env.step(actions[0])
    env.close(reason="External stop")
    assert replay("stopped", "External stop") == scored

    def fail(_):
        raise RuntimeError("Injected stop at monitor")

    with monkeypatch.context() as m:
        m.setattr("hma.world.trials._check", fail)
        with pytest.raises(RuntimeError, match="Injected stop"):
            run(env, [job], actions, record=True)
    assert replay("failed", "Injected stop at monitor") == scored


def test_interrupted_finish_preserves_claim_and_reset_clears_reason(tmp_path, monkeypatch):
    env = Trials(dx=0.1)
    job = Scenario(19, "validation")
    env.reset([job], record=True)

    def interrupt():
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(env._engine.monitor, "read", interrupt)
        with pytest.raises(KeyboardInterrupt):
            env.finish(claimed=[True])
    path = tmp_path / "interrupted.npz"
    env.save_inputs(path)
    archive = _read_inputs(path)
    _, _, actions, claims = archive.inputs
    assert len(actions) == 0 and claims.tolist() == [True] and archive.trace_device is None
    assert archive.original_attempt == dict(
        scope="batch", status="stopped", reason="Interrupted by KeyboardInterrupt"
    )
    env.reset([job])
    env.close()
    path = tmp_path / "unscored.npz"
    env.save_inputs(path)
    assert _read_inputs(path).original_attempt == dict(scope="batch", status="stopped", reason=None)


def test_attempt_is_bound_and_cannot_contradict_scored_trace(recorded_trial, tmp_path):
    path = tmp_path / "trial.npz"
    config = json.loads(recorded_trial["config"].item())
    config["original_attempt"]["status"] = "stopped"
    np.savez(path, **dict(recorded_trial, config=json.dumps(config)))
    with pytest.raises(ValueError, match="Invalid trial inputs"):
        read_inputs(path)
    del config["input_sha256"]
    config["input_sha256"] = _binding(config, recorded_trial["actions"], recorded_trial["claims"])
    np.savez(path, **dict(recorded_trial, config=json.dumps(config)))
    with pytest.raises(ValueError, match="original trial attempt"):
        read_inputs(path)


def test_reader_requires_complete_trial_evidence(recorded_trial, tmp_path):
    path = tmp_path / "partial.npz"
    for key in ("signals", "w0_frames", "w0_summary", "w0_cut_cells", "soil"):
        np.savez(path, **{k: v for k, v in recorded_trial.items() if k != key})
        with pytest.raises(ValueError, match=key):
            read_inputs(path)
    for key in ("source_sha256", "versions", "revision", "device"):
        np.savez(path, **{k: v for k, v in recorded_trial.items() if k != key})
        with pytest.raises(ValueError, match="provenance"):
            read_inputs(path)
    soil = json.loads(recorded_trial["soil"].item())
    soil["density"] += 1
    np.savez(path, **dict(recorded_trial, soil=json.dumps(soil)))
    with pytest.raises(ValueError, match="soil"):
        read_inputs(path)


def test_reader_checks_soil_on_command_archives(recorded_trial, tmp_path):
    path = tmp_path / "commands.npz"
    commands = {
        k: v for k, v in recorded_trial.items() if not k.startswith("w0_") and k != "signals"
    }
    np.savez(path, **commands)
    with pytest.raises(ValueError, match="Missing state evidence"):
        read_inputs(path)
    config = json.loads(commands["config"].item())
    del config["input_sha256"]
    config["trace"] = False
    config["input_sha256"] = _binding(config, commands["actions"], commands["claims"])
    commands["config"] = np.array(json.dumps(config))
    del commands["soil"]
    np.savez(path, **commands)
    with pytest.raises(ValueError, match="soil"):
        read_inputs(path)
    config = json.loads(commands["config"].item())
    config["schema"] = 1
    del config["input_sha256"], config["scoring"], config["original_attempt"], config["trace"]
    legacy = dict(config=json.dumps(config), actions=commands["actions"], claims=commands["claims"])
    np.savez(path, **legacy)
    assert read_inputs(path)[1] == [Scenario(19, "validation")]
    np.savez(path, **legacy, soil="{}")
    with pytest.raises(ValueError, match="soil"):
        read_inputs(path)


def test_reader_checks_every_lane(recorded_trial, tmp_path):
    data = recorded_trial.copy()
    config = json.loads(data.pop("config").item())
    config["jobs"] *= 2
    config["site_sha256"] = _identity([Scenario(**j) for j in config["jobs"]], config["dx"])
    for key in ("actions", "issued", "signals", "mean_velocity"):
        data[key] = data[key].repeat(2, axis=1)
    data["claims"] = data["claims"].repeat(2)
    del config["input_sha256"]
    config["input_sha256"] = _binding(config, data["actions"], data["claims"])
    data["config"] = json.dumps(config)
    data.update({"w1_" + k[3:]: v for k, v in recorded_trial.items() if k.startswith("w0_")})
    path = tmp_path / "batch.npz"
    np.savez(path, **data)
    assert read_inputs(path)[0]["count"] == 2
    for key in ("w1_packet_velocity", "signals", "mean"):
        damaged = data.copy()
        if key == "mean":
            damaged["mean_velocity"] = recorded_trial["mean_velocity"]
        elif key == "signals":
            damaged[key] = recorded_trial[key]
        else:
            del damaged[key]
        np.savez(path, **damaged)
        with pytest.raises(ValueError, match=key):
            read_inputs(path)


def test_replay_initial_state_and_failure_inputs(tmp_path, monkeypatch, capsys):
    job = Scenario(19, "validation")
    env = Trials(dx=0.1)
    path = tmp_path / "initial.npz"
    env.reset([job], record=True)
    env.finish(claimed=[True])
    env.save_inputs(path)
    monkeypatch.setattr(sys, "argv", ["experiment", str(path), "--replay"])
    capsys.readouterr()
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["decisions"] == 0 and report["trace_compared"]
    assert report["original_attempt"]["status"] == "scored"
    assert report["results"][0]["false_finish"]
    assert report["first_different_channel"] is None

    env.reset([job], record=True)
    monkeypatch.setattr(env._engine.monitor, "read", lambda: {"peak_tilt_rad": np.array([0.36])})
    actions = job.commands()[:1]
    with pytest.raises(MachineFault, match="tilt"):
        env.step(actions)
    env.close()
    failed = tmp_path / "failure.npz"
    env.save_inputs(failed)
    np.testing.assert_array_equal(read_inputs(failed)[2], actions[None])


def test_actual_command_archive_and_learning_use_only_train_sites(tmp_path, monkeypatch):
    from dataclasses import replace

    from hma.world.material import SOILS

    env = Trials(dx=0.1, horizon=32)
    job = Scenario(71)
    actions = job.commands()[:32, None]
    actions[:, 0, 0] += 0.06
    with pytest.raises(ValueError, match="training sites"):
        run(env, [Scenario(71, "test")], actions, learn=True)
    result = run(env, [job], actions, learn=True, claimed=[True])
    assert result["updates"] == 1 and result["mean_training_mse"] > 0
    path = tmp_path / "decisions.npz"
    env.save_inputs(path)
    with pytest.raises(FileExistsError):
        env.save_inputs(path)
    config, jobs, replay, claims = read_inputs(path)
    np.testing.assert_array_equal(replay, actions)
    assert jobs == [job] and claims.tolist() == [True]
    other = run(Trials(**config), jobs, replay, claimed=claims)
    assert other["results"] == result["results"]
    with monkeypatch.context() as m:
        m.setitem(SOILS, "sand", replace(SOILS["sand"], stiffness=6e6))
        with pytest.raises(ValueError, match="changed site"):
            read_inputs(path)
    with np.load(path) as a:
        config = a["config"].item().replace('"seed": 71', '"seed": 70')
    np.savez(path, config=config, actions=actions, claims=claims)
    with pytest.raises(ValueError, match="changed site"):
        read_inputs(path)


def test_clay_archive_reconstructs_driver_and_rejects_bad_commands(tmp_path):
    job = Scenario(5, material="clay")
    env = Trials(material="clay", dx=0.1)
    env.reset([job])
    env.step(job.commands()[:1])
    env.close()
    path = tmp_path / "clay.npz"
    env.save_inputs(path)
    config, jobs, actions, claims = read_inputs(path)
    assert config["count"] == 1 and config["material"] == "clay"
    assert run(Trials(**config), jobs, actions, claimed=claims)["decisions"] == 1
    with np.load(path) as a:
        params = a["config"]
    actions[0, 0, 4] = 999.0
    np.savez(path, config=params, actions=actions, claims=claims)
    with pytest.raises(ValueError):
        read_inputs(path)
    np.savez(path, config="{}", actions=actions, claims=claims)
    with pytest.raises(ValueError):
        read_inputs(path)


def test_depth_is_recorded_only_when_requested(recorded_trial, tmp_path):
    with pytest.raises(ValueError, match="RGB camera"):
        Trials(depth=True)
    with pytest.raises(ValueError, match="colour, depth"):
        Trials(camera=True, colour=False)
    config = json.loads(recorded_trial["config"].item())
    assert "depth" not in config and "colour" not in config
    commands = {
        key: value
        for key, value in recorded_trial.items()
        if key not in ("config", "signals") and not key.startswith("w0_")
    }
    path = tmp_path / "depth.npz"
    for camera, depth in ((True, True), (False, True), (True, 1)):
        config.pop("input_sha256", None)
        config |= dict(camera=camera, depth=depth, trace=False)
        config["input_sha256"] = _binding(config, commands["actions"], commands["claims"])
        np.savez(path, config=json.dumps(config), **commands)
        if camera and depth is True:
            settings = read_inputs(path)[0]
            assert Trials(**settings).depth
        else:
            with pytest.raises(ValueError):
                read_inputs(path)
    for depth, colour in ((True, False), (False, False), (True, 0)):
        config.pop("input_sha256")
        config |= dict(camera=True, depth=depth, colour=colour)
        config["input_sha256"] = _binding(config, commands["actions"], commands["claims"])
        np.savez(path, config=json.dumps(config), **commands)
        if depth and colour is False:
            settings = read_inputs(path)[0]
            assert not Trials(**settings).colour
        else:
            with pytest.raises(ValueError):
                read_inputs(path)


def test_requested_slopes_survive_the_soil_solver():
    import warp as wp

    from hma.world.avalanche import Avalanche
    from hma.world.material import SOILS

    for name, soil in SOILS.items():
        target = Scenario(35, material=name).target(0.1)[None]
        h = wp.array(target.copy(), device="cpu")
        c = wp.zeros_like(h)
        slope = Avalanche(1, 0.1, 1 / 256, "cpu", soil)
        for _ in range(slope.period):
            slope.apply(h, c)
        np.testing.assert_array_equal(h.numpy(), target)


def test_repeated_observations_and_unfinished_claim():
    w = Trials(dx=0.1, horizon=3)
    job = Scenario(9)
    commands = job.commands()[:3]
    assert set(job.specification()) == {
        "swing_deg",
        "near_m",
        "far_m",
        "width_m",
        "floor_m",
        "side_offset_m",
        "bank_slope",
        "receive_above_y_m",
        "volume_tolerance",
        "max_off_target",
        "min_delivery",
        "grade_tolerance_m",
        "min_cut_fraction",
        "edge_tolerance_m",
    }

    def run(claim):
        (start,) = w.reset([job])
        assert set(start) == {
            "joint",
            "track",
            "pressure",
            "velocity",
            "gyro",
            "specific_force",
            "timestamp",
        }
        obs = [vector(start)]
        for row in commands:
            obs.append(vector(w.step([row])[0]))
        with pytest.raises(RuntimeError):
            w.step([commands[0]])
        (result,) = w.finish(claimed=[claim])
        with pytest.raises(RuntimeError):
            w.finish()
        assert result["steps"] == 24 and result["shaft_j"] > 0
        assert result["missing_m3"] == result["target_m3"]
        assert result["false_finish"] == claim
        assert result["timeout"] != claim
        assert not result["complete"]
        return obs

    a, b = run(True), run(False)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(a[0], a[1])
    assert not np.array_equal(a[1], a[2])


def test_stop_blocks_future_observations_and_score(monkeypatch):
    w = Trials(dx=0.1)
    job = Scenario(7)
    cmd = job.commands()[:1]
    with pytest.raises(ValueError):
        w.reset([Scenario(7, material="clay")])
    w.reset([job])
    q, v = w.state()
    np.testing.assert_array_equal(q[0], w.data.qpos)
    np.testing.assert_array_equal(v[0], w.data.qvel)
    assert w.terrain.height.shape[0] == 1 and w.contact_peaks() == (0, 0)
    for action in (cmd[0], cmd * np.nan, cmd + 5, np.full((1, 6), 1j)):
        with pytest.raises(ValueError):
            w.step(action)
    assert w.tick == 0
    with monkeypatch.context() as m:
        m.setattr(w._engine.monitor, "read", lambda: {"peak_tilt_rad": np.array([0.36])})
        with pytest.raises(MachineFault, match="tilt"):
            w.step(cmd)
        with pytest.raises(RuntimeError, match="Reset"):
            w.step(cmd)
        with pytest.raises(RuntimeError, match="valid"):
            w.finish()
    with pytest.raises(MachineFault, match="unsupported"):
        _check({"peak_tilt_rad": np.zeros(2), "longest_unsupported_s": np.array([0, 0.1])})
    w.reset([job])
    w.step(cmd)
    assert w.finish()[0]["steps"] == 8


@pytest.mark.parametrize("channel", ["work", "ground"])
def test_transient_fault_is_sticky_within_a_decision(monkeypatch, channel):
    env = Trials(dx=0.1)
    job = Scenario(83)
    env.reset([job])
    circuit = env._cpu.circuit
    settle = circuit.settle

    def damage(data):
        settle(data)
        if data.time <= 2 / env.hz:
            sign = 1 if data.time == 1 / env.hz else -1
            if channel == "ground":
                env._terrain.height.numpy()[0, 10:20, 10:20] += 0.0625 * sign
            else:
                circuit.sample["work"] += 1000 * sign
                circuit.sample["residual"] -= 1000 * sign

    monkeypatch.setattr(circuit, "settle", damage)
    with pytest.raises(RuntimeError, match="substep"):
        env.step(job.commands()[:1])
    with pytest.raises(RuntimeError):
        env.finish()


def test_masked_input_and_rounded_limits():
    from hma.machine.kinematics import JOINT_LIMITS
    from hma.world.drive import SPEED

    env = Trials(dx=0.1)
    job = Scenario(83)
    env.reset([job])
    hidden = np.ma.array(job.commands()[0], mask=[0, 0, 0, 0, 1, 1])
    with pytest.raises(ValueError):
        env.step([hidden])
    with pytest.raises(ValueError):
        env.finish(claimed=np.ma.array([True], mask=True))
    high = np.array([np.pi, *(b for _, b in JOINT_LIMITS.values()), SPEED, SPEED])
    rounded = high.astype(np.float32)
    with pytest.raises(ValueError):
        env.step([np.nextafter(rounded, np.float32(np.inf))])
    env.step([rounded])
    env.step([rounded.tolist()])
    assert (env._actions[-1] <= high).all()


def test_contact_screen_matches_independent_mesh_interpolation():
    from hma.world.verify import _RUNNERS, _overlap

    w = Trials(dx=0.1)
    job = Scenario(13)
    w.reset([job])
    world = w._cpu
    world.height[:] = job.bed(w.dx) + world.data.site("bucket_tip").xpos[2] + 0.35
    w._terrain.height.assign(world.height[None])
    w._terrain._pose_cpu(world.data)
    w._screen.observe()
    parts = (*_RUNNERS, "bucket_shell", "bucket_cheek_1", "bucket_cheek_2")
    peaks = np.array([_overlap(world, name) for name in parts])
    assert peaks[:, 1].max() > 0.05
    np.testing.assert_allclose(
        w._screen.peak.numpy()[0], [peaks[:3, 0].max(), peaks[:, 1].max()], atol=1e-5
    )


@pytest.mark.skipif(os.getenv("HMA_TEST_CUDA") != "1", reason="requires CUDA")
def test_seeded_batch_isolation_and_cpu_parity():
    jobs = [Scenario(0), Scenario(19)]
    cmds = np.stack([j.commands(challenge=True) for j in jobs], axis=1)
    gpu = Trials(2, dx=0.1, device="cuda:0", ideal=True)
    cpu = Trials(dx=0.1, ideal=True)
    cpu.reset(jobs[:1])
    gpu.reset(jobs)
    for row in cmds[:16]:
        a, b = gpu.step(row)
        (c,) = cpu.step(row[:1])
    np.testing.assert_allclose(a["joint"], c["joint"], atol=1e-4)
    left, right = gpu.finish()
    assert left["shaft_j"] == pytest.approx(cpu.finish()[0]["shaft_j"], rel=0.01)
    assert left["target_m3"] != right["target_m3"]
    gpu.reset(reversed(jobs))
    for row in cmds[:16]:
        flipped = gpu.step(row[::-1])
    np.testing.assert_allclose(vector(flipped[1]), vector(a), atol=1e-5)
    assert gpu.finish()[1]["shaft_j"] == pytest.approx(left["shaft_j"])
    gpu.reset(jobs)
    ground = gpu._terrain.height
    damaged = ground.numpy()
    damaged[1, 10:20, 10:20] += 0.0625
    ground.assign(damaged)
    with pytest.raises(RuntimeError, match=r"soil mass balance in worlds \[1\]"):
        gpu.step(cmds[0])
    gpu.reset(jobs)
    gpu.step(cmds[0])
