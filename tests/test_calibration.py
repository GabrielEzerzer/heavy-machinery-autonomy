import ast
import json
import sys
import types
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest

from hma.hydraulics import draw_machine
from hma.hydraulics.estimate import Estimate, Move, Readings, estimate
from hma.machine.model import TIMESTEP
from hma.train.evaluate import config_settings, on_calibrated_base, read_config
from hma.train.scene import PropScene
from hma.train.task import DEV_BASE, Settings, TurnSettings
from hma.train.turn import ACTIONS, TurnScene

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "mock" / "calibration" / "machines.json"
SEED = DEV_BASE + 3
VALVES = 4
CALIBRATED = replace(Settings(), calibrated_base=True)
CALIBRATED_TURN = replace(TurnSettings(), calibrated_base=True)
ESTIMATOR_IMPORTS = {"__future__", "dataclasses", "numpy", "numba", "hma.hydraulics.circuit",
                     "hma.machine.model"}


def fixture_machines():
    for row in json.loads(FIXTURE.read_text(encoding="utf-8")):
        machine = replace(draw_machine(row["seed"]),
                          **{k: np.array(v, float) for k, v in row["set"].items()})
        yield machine, np.array(row["band"], float), row["within"]


def lead(delay, lag):
    return np.round(delay / TIMESTEP) * TIMESTEP + lag


@pytest.fixture(scope="module")
def recovered():
    from hma.train.calibrate import record

    return [(machine, band, within, record(machine, band))
            for machine, band, within in fixture_machines()]


def test_the_estimator_recovers_the_parameters_of_the_fixed_machines(recovered):
    for machine, band, within, readings in recovered:
        found = estimate(readings)
        dead = found.deadband - machine.deadband
        assert 0.0 <= dead[0] <= within["swing_deadband"]
        assert np.all(np.abs(dead[1:]) <= within["deadband"])
        assert np.all(np.abs(lead(found.delay, found.lag) - lead(machine.delay, machine.lag))
                      <= within["lead"])
        assert abs(found.sensor_latency - machine.sensor_latency) <= within["latency"]
        assert np.all(np.abs(found.band - band) <= within["band"])
        product = found.area * found.spool_flow[:, None]
        truth = machine.gain[:, None] * machine.curve * machine.spool_flow[:, None]
        for j, k in within["product_knots"]:
            assert abs(product[j, k] / truth[j, k] - 1.0) <= within["product"]
        tank = np.array(within["tank_chambers"])
        error = found.pressure_offset - machine.pressure_offset
        assert np.all(np.abs(error[tank[:, 0], tank[:, 1]]) <= within["offset"])


def test_calibration_is_the_same_for_a_seed_whatever_ran_before(recovered):
    from hma.train.calibrate import record

    machine, band, _, first = recovered[0]
    again = record(machine, band)
    for a, b in zip(first.moves, again.moves, strict=True):
        for name in ("commands", "positions", "velocities", "pressures", "gyro"):
            assert np.array_equal(getattr(a, name), getattr(b, name))


def test_the_estimator_reads_nothing_but_the_sensed_readings():
    tree = ast.parse((ROOT / "src" / "hma" / "hydraulics" / "estimate.py").read_text("utf-8"))
    imported = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    imported |= {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import)
                 for alias in node.names}
    assert imported <= ESTIMATOR_IMPORTS
    assert {f.name for f in fields(Move)} == {"kind", "joint", "commands", "positions",
                                               "velocities", "pressures", "gyro"}
    assert [f.name for f in fields(Readings)] == ["moves"]
    assert list(estimate.__annotations__) == ["readings", "return"]


def told_by(machine):
    return replace(machine, deadband=np.full(4, 0.05))


def test_the_calibrated_base_tells_the_told_controller_the_estimates(monkeypatch):
    from hma.hydraulics import ToldController
    from hma.train import calibrate
    from hma.train.scene import CONTROL_HZ
    from hma.train.task import PropPath

    calls = []

    def stub(machine, drawn, filler=False):
        calls.append((machine.seed, drawn, filler))
        return told_by(machine), np.array([0.07, 0.12])

    monkeypatch.setattr(calibrate, "calibrated", stub)
    scene = PropScene(1, "machines", settings=CALIBRATED)
    scene.reset(0, SEED)
    assert calls == [(SEED, True, False)]
    assert type(scene.controllers[0]) is ToldController
    told = scene.controllers[0].machine
    assert np.array_equal(told.deadband, np.full(4, 0.05))
    scripted = ToldController(PropPath(scene.tasks[0], scene.pivot), CONTROL_HZ, told)
    for _ in range(40):
        sensed = scene.layer.observe()
        expected = scripted(scene.k[0] * scene.period, sensed.positions[0], sensed.pressures[0])
        scene.step(np.zeros((1, VALVES)))
        assert np.array_equal(scene.sent[0], expected)


def test_the_calibrated_turn_base_tells_the_told_turn_controller_the_estimates(monkeypatch):
    from hma.train import calibrate
    from hma.train.turn import ToldTurnController

    band = np.array([0.07, 0.12])
    monkeypatch.setattr(calibrate, "calibrated",
                        lambda machine, drawn, filler=False: (told_by(machine), band))
    scene = TurnScene(1, "machines", settings=CALIBRATED_TURN)
    scene.reset(0, SEED)
    controller = scene.controllers[0]
    assert type(controller) is ToldTurnController
    assert np.array_equal(controller.machine.deadband, np.full(4, 0.05))
    assert np.array_equal(controller.band, band)
    assert not np.array_equal(controller.band, scene.track_band[0])
    scene.step(np.zeros((1, ACTIONS)))


def test_with_the_calibrated_base_off_no_calibration_runs(monkeypatch):
    stub = types.ModuleType("hma.train.calibrate")
    monkeypatch.setitem(sys.modules, "hma.train.calibrate", stub)
    for scene_type, settings in ((PropScene, Settings()), (TurnScene, TurnSettings())):
        plain = scene_type(1, "machines")
        off = scene_type(1, "machines", settings=replace(settings, calibrated_base=False))
        plain.reset(0, SEED)
        off.reset(0, SEED)
        actions = np.random.default_rng(3).uniform(-0.05, 0.05, (30, 1, plain.actions))
        for action in actions:
            a, b = plain.step(action), off.step(action)
            assert all(np.array_equal(x, y) for x, y in zip(a[:3], b[:3], strict=True))
            assert np.array_equal(plain.sent, off.sent)


def test_the_calibrated_base_is_refused_in_direct_mode_or_with_another_base(tmp_path):
    for scene, settings in ((PropScene, CALIBRATED), (TurnScene, CALIBRATED_TURN)):
        with pytest.raises(ValueError, match="residual mode only"):
            scene(1, "nominal", "direct", settings=settings)
        for other in ("told_base", "centred_base"):
            with pytest.raises(ValueError, match="only one"):
                scene(1, "nominal", settings=replace(settings, **{other: True}))
        assert scene(1, "nominal", settings=settings).obs_size == scene(1, "nominal").obs_size
    for task in ({}, {"task": "turn"}):
        kind = task.get("task", "prop")
        config = {"scale": 0.3, "mode": "direct", "calibrated_base": True, **task}
        (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
        with pytest.raises(ValueError, match="residual mode only"):
            read_config(tmp_path)
        for other in ("told_base", "centred_base"):
            (tmp_path / "config.json").write_text(
                json.dumps({**config, "mode": "residual", other: True}), encoding="utf-8")
            with pytest.raises(ValueError, match="only one"):
                read_config(tmp_path)
        config["mode"] = "residual"
        (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
        settings = config_settings(read_config(tmp_path), kind)
        assert settings.calibrated_base and not settings.told_base
        del config["calibrated_base"]
        (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
        assert not config_settings(read_config(tmp_path), kind).calibrated_base


def test_a_told_base_checkpoint_runs_on_the_calibrated_base_only_by_request(tmp_path):
    config = {"scale": 0.3, "mode": "residual", "told_base": True}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    read = read_config(tmp_path)
    assert config_settings(read).told_base and not config_settings(read).calibrated_base
    swapped = config_settings(on_calibrated_base(read))
    assert swapped.calibrated_base and not swapped.told_base
    with pytest.raises(ValueError, match="trained on the told base"):
        on_calibrated_base({**read, "told_base": False})


def test_play_and_score_refuse_the_calibrated_base_for_a_checkpoint_not_on_the_told_base(tmp_path):
    from hma.train.__main__ import main

    (tmp_path / "config.json").write_text(json.dumps({"scale": 0.3, "mode": "residual"}),
                                          encoding="utf-8")
    with pytest.raises(SystemExit, match="trained on the told base"):
        main(["play", "--checkpoint", str(tmp_path), "--calibrated-base"])
    with pytest.raises(SystemExit, match="trained on the told base"):
        main(["score", "--out", str(tmp_path / "out"), "--checkpoint", str(tmp_path),
              "--calibrated-base", "--smoke"])


@pytest.mark.parametrize("task", ["prop", "turn"])
def test_play_shows_the_calibrated_base_alone_beside_the_baseline(monkeypatch, task):
    from hma.train import play
    from hma.train.__main__ import main
    from hma.train.screen import BASELINE, labels
    from hma.train.screen import CALIBRATED as ALONE

    played = []
    monkeypatch.setattr(play, "watch", lambda rung, seed, *args: played.append(args) or [])
    main(["play", "--task", task, "--rung", "machines", "--calibrated-base"])
    told = CALIBRATED if task == "prop" else CALIBRATED_TURN
    assert played == [(None, "residual", told, None, task, None)]
    assert labels(False, told.calibrated_base) == (BASELINE, ALONE)


@pytest.mark.parametrize("base", ["told_base", "calibrated_base"])
def test_the_calibrated_note_names_the_base_the_checkpoint_was_trained_on(tmp_path, monkeypatch,
                                                                          base):
    from hma.train import __main__ as cli
    from hma.train import evaluate

    notes = []
    monkeypatch.setattr(evaluate, "score", lambda *args, **kwargs: [{"controller": "x"}])
    monkeypatch.setattr(evaluate, "write",
                        lambda rows, out, name, note="": notes.append(note) or tmp_path / "x")
    (tmp_path / "x").write_text("", encoding="utf-8")
    (tmp_path / "config.json").write_text(
        json.dumps({"scale": 0.3, "mode": "residual", base: True}), encoding="utf-8")
    cli.main(["score", "--out", str(tmp_path / "out"), "--checkpoint", str(tmp_path),
              "--calibrated-base", "--smoke"])
    assert notes == [cli.CALIBRATED_NOTE.format(base=base.replace("_", " "))]
    assert f"was trained on the {base.replace('_', ' ')} and ran here" in notes[0]


@pytest.mark.parametrize("task", ["prop", "turn"])
def test_score_runs_the_calibrated_base_alone_beside_the_baseline(tmp_path, monkeypatch, task):
    from hma.train import __main__ as cli
    from hma.train import evaluate

    runs, notes = [], []

    def run(rung, mode, seeds, machines, procs, checkpoint, settings=None, task="prop",
            held_out=False):
        runs.append((mode, checkpoint, settings, task, held_out))
        return [{"controller": "x"}]

    def write(rows, out, name, note=""):
        notes.append(note)
        (out / f"{name}.md").write_text(note, encoding="utf-8")
        return out / f"{name}.md"

    monkeypatch.setattr(evaluate, "score", run)
    monkeypatch.setattr(evaluate, "write", write)
    out = str(tmp_path / "out")
    cli.main(["score", "--out", out, "--task", task, "--calibrated-base", "--smoke"])
    told = CALIBRATED if task == "prop" else CALIBRATED_TURN
    assert runs == [("residual", None, None, task, False), ("residual", None, told, task, False)]
    assert notes == [cli.CALIBRATED_BASE_NOTE]
    runs.clear()
    cli.main(["score", "--out", out, "--task", task, "--calibrated-base", "--held-out", "2"])
    assert [r[2] for r in runs] == [None, told] and all(r[4] for r in runs)
    assert notes[-1].startswith(cli.CALIBRATED_BASE_NOTE + "Held-out set: seeds 20,000,000")
    with pytest.raises(SystemExit, match="already holds a held-out table"):
        cli.main(["score", "--out", out, "--task", task, "--calibrated-base", "--held-out", "2"])


def test_the_calibrated_base_told_the_truth_scores_as_the_told_base(monkeypatch):
    from hma.train import calibrate
    from hma.train.evaluate import run_group
    from hma.train.turn import track_band

    monkeypatch.setattr(calibrate, "calibrated",
                        lambda machine, drawn, filler=False: (machine,
                                                              track_band(machine.seed, drawn)))
    told = run_group("machines", "residual", [SEED], 1, None,
                     replace(TurnSettings(), told_base=True), "turn")
    calibrated = run_group("machines", "residual", [SEED], 1, None, CALIBRATED_TURN, "turn")
    assert told[0]["controller"] == "baseline"
    assert calibrated[0]["controller"] == "calibrated base"
    assert {**calibrated[0], "controller": "baseline"} == told[0]


@pytest.mark.train_extra
@pytest.mark.parametrize("task", [[], ["--task", "turn"]])
def test_train_refuses_the_calibrated_base_and_a_checkpoint_that_holds_it(tmp_path, task):
    from hma.train.__main__ import main

    run = tmp_path / "run"
    with pytest.raises(SystemExit) as refused:
        main(["train", "--out", str(run), *task, "--calibrated-base", "--smoke"])
    assert refused.value.code == 2
    (run / "checkpoint").mkdir(parents=True)
    config = {"task": task[-1] if task else "prop", "mode": "residual", "calibrated_base": True}
    (run / "checkpoint" / "config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(SystemExit, match="holds the calibrated base"):
        main(["train", "--out", str(run), "--resume", "--smoke"])


def test_the_estimate_tells_a_machine_the_told_base_can_run(recovered):
    from hma.train.calibrate import told_machine

    machine, _, _, readings = recovered[0]
    found = estimate(readings)
    assert isinstance(found, Estimate)
    told = told_machine(machine.seed, found)
    assert np.all(np.diff(told.curve, axis=1) >= 0.0)
    assert np.allclose(told.curve[:, -1], 1.0) and np.all(told.curve[:, 0] == 0.0)
    assert np.allclose(told.gain[:, None] * told.curve, found.area)


def test_a_move_records_exactly_what_the_sensors_report():
    from hma.train.calibrate import Pad, routine

    pad = Pad()
    observe, seen = pad.layer.observe, []

    def logged():
        seen.append(observe())
        return seen[-1]

    pad.layer.observe = logged
    kind, joint, pose, plan = next(m for m in routine() if m[0] == "overrun")
    move = pad.run(draw_machine(SEED), np.full(2, 0.1), kind, joint, pose, plan, np.zeros(3), 0)
    assert len(seen) == len(plan)
    for name in ("positions", "velocities", "pressures"):
        assert np.array_equal(getattr(move, name), np.stack([getattr(s, name)[0] for s in seen]))


def test_the_gyro_is_read_like_the_scene_reads_it():
    from hma.train.calibrate import DECISION, Pad, routine
    from hma.train.scene import GYRO_NOISE

    kind, joint, pose, plan = next(m for m in routine() if m[0] == "rest")
    bias = np.array([0.001, -0.002, 0.003])
    move = Pad().run(draw_machine(SEED), np.full(2, 0.1), kind, joint, pose, plan, bias, 0)
    assert move.gyro.shape == (len(plan) // DECISION, 3)
    spread = np.abs(move.gyro - bias)
    assert spread.max() <= 1.5 * GYRO_NOISE
    assert spread.max() >= 0.5 * GYRO_NOISE


def test_each_move_draws_its_own_sensor_noise():
    from hma.train.calibrate import NOISE_STREAM, Pad, routine

    pad, machine = Pad(), draw_machine(SEED)
    kind, joint, pose, plan = next(m for m in routine() if m[0] == "rest")
    first, again, other = (pad.run(machine, np.full(2, 0.1), kind, joint, pose, plan,
                                   np.zeros(3), move) for move in (0, 0, 1))
    assert np.array_equal(first.pressures, again.pressures)
    assert not np.array_equal(first.pressures, other.pressures)
    rows = []
    for noise in (None, (machine.seed, NOISE_STREAM, 0), None):
        pad.layer.reset(0, machine, np.asarray(pose, float), noise=noise)
        rows.append(pad.layer.observe().pressures[0].copy())
    assert np.array_equal(rows[0], rows[2]) and not np.array_equal(rows[0], rows[1])


def test_scoring_does_not_calibrate_filler_slots(monkeypatch):
    from hma.train import calibrate, evaluate

    def refuse(*_):
        raise AssertionError("a filler slot was calibrated")

    monkeypatch.setattr(calibrate, "record", refuse)
    told, band = calibrate.calibrated(draw_machine(SEED), True, filler=True)
    assert told.seed == SEED and band.shape == (2,)

    class Scene:
        n, actions = 3, VALVES

        def __init__(self):
            self.resets = []

        def reset(self, slot, seed, filler=False):
            self.resets.append((slot, filler))
            return np.zeros(2)

        def step(self, actions):
            return np.zeros((self.n, 2)), None, np.ones(self.n, bool), [{"cut_short": False}] * 3

    monkeypatch.setattr(evaluate, "episode_row", lambda scene, slot, info, controller: {})
    scene = Scene()
    evaluate._run_round(scene, {1: SEED}, 0, None, "base")
    assert scene.resets[:3] == [(0, True), (1, False), (2, True)]
    assert all(filler for _, filler in scene.resets[3:])


def test_the_raises_of_a_machine_at_the_slow_corner_of_the_draws_stop_short_of_the_limits(
        monkeypatch):
    from hma.train import calibrate

    full = calibrate.routine()
    watched = [k for k, (kind, joint, *_) in enumerate(full)
               if kind == "push" and joint == 1][:4] + [20]
    pad = calibrate.Pad()
    model, adr = pad.scene.model, np.atleast_1d(pad.layer._qpos).ravel()[:4]
    limits = model.jnt_range[[int(np.flatnonzero(model.jnt_qposadr == a)[0]) for a in adr]]
    step, seen = pad.layer.step, {"lo": np.full(4, np.inf), "hi": np.full(4, -np.inf)}

    def tracked():
        step()
        q = pad.scene.data.qpos[adr]
        seen["lo"], seen["hi"] = np.minimum(seen["lo"], q), np.maximum(seen["hi"], q)

    pad.layer.step = tracked
    run, margins = calibrate.Pad.run, {}

    def logged(self, *args, **kwargs):
        seen["lo"], seen["hi"] = np.full(4, np.inf), np.full(4, -np.inf)
        found = run(self, *args, **kwargs)
        margins[args[7]] = np.minimum(seen["lo"] - limits[:, 0], limits[:, 1] - seen["hi"])
        return found

    monkeypatch.setattr(calibrate, "_PAD", [pad])
    monkeypatch.setattr(calibrate, "routine", lambda: full[:max(watched) + 1])
    monkeypatch.setattr(calibrate.Pad, "run", logged)
    machine = replace(draw_machine(DEV_BASE + 20), delay=np.full(4, 0.6), lag=np.full(4, 0.4),
                      sensor_latency=0.2, spool_flow=np.full(4, 1.2), gain=np.full(4, 1.1),
                      deadband=np.zeros(4))
    calibrate.record(machine, np.full(2, 0.1))
    for move in watched:
        assert margins[move][1:].min() > 0.02, (move, margins[move])
