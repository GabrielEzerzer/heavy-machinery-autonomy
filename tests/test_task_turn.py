"""An approved turn plan becomes the turning task with its prop distance and signed turn, the sign
is the one the scene turns, every plan the turning controller was not trained for is refused with a
reason and opens no window, and a checkpoint must have been trained on the plan's task."""

import argparse
import json
import math
import re
from dataclasses import replace

import pytest

from conftest import task_json
from hma.task import DEMO_SCENE
from hma.task.__main__ import main, run_plan
from hma.task.checks import Plan, bearing
from hma.task.prop import CannotRun
from hma.task.scene import Pose, Scene, Zone
from hma.task.spec import TaskType
from hma.task.turn import middle, turn_task
from hma.train.play import episodes, summary
from hma.train.task import DEV_BASE, TURN_SHAPE, TurnSettings, TurnTask

SEED = DEV_BASE + 3
HERE = DEMO_SCENE.machine
FAR, NEAR = DEMO_SCENE.marker("M2"), DEMO_SCENE.marker("M1")
TURN = Plan(TaskType.turn, HERE, HERE, target=FAR, prop_xy=(4.3, 0.0))
PROP = Plan(TaskType.prop, HERE, HERE, hold_s=5.0, prop_xy=(4.3, 0.0))
INSTRUCTION = "prop up on the bucket and turn the tracks to face the far marker"


def flat_with(*zones):
    return Scene(HERE, DEMO_SCENE.markers, (), (), zones, 1.0)


def box(x0, x1, height=0.0, slope=0.0):
    return Zone("Z", "zone", ((x0, -2.0), (x1, -2.0), (x1, 2.0), (x0, 2.0)), height, slope, 0.0)


def turn_source(marker="M2"):
    return lambda instruction, scene: task_json(task_type="turn", marker_id=marker)


def args(**changes):
    return argparse.Namespace(**{"machine_seed": None, "machine": None, "rung": "nominal",
                                 "checkpoint": None, **changes})


def checkpoint(tmp_path, task):
    folder = tmp_path / task
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"mode": "residual", "scale": 0.3,
                                                    "task": task}), encoding="utf-8")
    return str(folder)


def test_a_turn_plan_becomes_a_task_with_its_distance_and_every_other_value_mid_range():
    s = TurnSettings()
    task = turn_task(replace(TURN, prop_xy=(5.1, 0.0)), DEMO_SCENE, SEED)
    assert isinstance(task, TurnTask) and (task.prop_x, task.seed) == (5.1, SEED)
    assert (task.target, task.ramp_up, task.ramp_down, task.pitch, task.start_z) == (
        middle(s.target), middle(s.ramp), middle(s.ramp_down), middle(s.pitch), middle(s.lift))
    assert (task.settle, task.recentre) == (middle(s.settle), middle(s.recentre))
    assert task.turn == pytest.approx(TURN_SHAPE * abs(task.heading) / middle(s.rate))
    assert task.hold == task.settle + task.turn
    assert task.final == s.place + task.recentre + s.final and task.wait == s.wait


@pytest.mark.parametrize(("marker", "side"), [(FAR, "left"), (NEAR, "right")])
def test_the_plan_turns_the_machine_to_face_its_marker_either_way(capsys, marker, side):
    def headless(rung, seed, checkpoint, task, kind, briefing=None):
        *_, (scenes, outcomes) = episodes(rung, seed, task=task, kind=kind)
        for label, scene, info in zip(("baseline", "trained"), scenes, outcomes, strict=True):
            print(summary(label, info, scene))
        return outcomes

    plan = replace(TURN, target=marker)
    step = bearing(HERE.xy, marker.xy) - HERE.heading_deg
    assert math.degrees(turn_task(plan, DEMO_SCENE, SEED).heading) == pytest.approx(step)
    assert run_plan(plan, args(), headless) == 0
    out = capsys.readouterr().out
    assert f"turn the tracks {abs(step):.1f} degrees to the {side}" in out
    turned = [float(x) for x in re.findall(r"heading (-?[\d.]+) deg for a step", out)]
    assert "baseline: pass" in out and "trained: pass" in out
    assert len(turned) == 2 and all(abs(t - step) < 1.5 for t in turned)


@pytest.mark.parametrize(
    ("plan", "scene", "settings", "reason"),
    [
        (replace(TURN, stand=Pose(2.0, 0.0, 0.0), prop_xy=(6.3, 0.0)), DEMO_SCENE, None,
         "drives the machine 2.0 m first, and there is no controller for driving yet; only "
         "turning from where the machine stands can run"),
        (replace(TURN, target=DEMO_SCENE.marker("M4")), DEMO_SCENE, None,
         "A turn of 53.7 degrees is more than one propped turn covers: the turning controller "
         "was trained on turns of 5 to 22 degrees, and a larger turn is not split into several."),
        (replace(TURN, target=DEMO_SCENE.marker("M3")), DEMO_SCENE, None,
         "A turn of 0.0 degrees is less than the 5 to 22 degrees"),
        (replace(TURN, prop_xy=(3.8, 0.0)), DEMO_SCENE, None,
         "press 3.80 m ahead of the machine; the turning controller was trained on 4 to 6.5 m"),
        (TURN, flat_with(box(-3.0, 3.0, slope=5.0)), None,
         "under the machine at (0.0, 0.0) slopes 5 degrees; the turning controller"),
        (TURN, flat_with(box(4.0, 8.0, slope=5.0)), None,
         "under the bucket at (4.3, 0.0) slopes 5 degrees"),
        (TURN, flat_with(box(4.0, 8.0, height=0.3)), None,
         "0.30 m higher than under the machine; the turning controller"),
        (replace(TURN, prop_xy=(3.5, 0.0)), DEMO_SCENE, TurnSettings(prop_x=(3.0, 6.5)),
         "The arm cannot follow the turning path to the point 3.50 m ahead"),
    ],
)
def test_a_turn_the_controller_was_not_trained_for_is_refused_with_its_reason(plan, scene,
                                                                              settings, reason):
    with pytest.raises(CannotRun, match=re.escape(reason)):
        turn_task(plan, scene, SEED, settings)


def test_an_approved_turn_goes_to_the_viewer_as_a_turning_task(capsys, tmp_path):
    shown = []
    code = main([INSTRUCTION, "--run", "--cache", str(tmp_path)], source=turn_source(),
                confirm=lambda plan: True, show=lambda *a: shown.append(a) or (None, None))
    out = capsys.readouterr().out
    ((rung, seed, ckpt, task, kind, briefing),) = shown
    assert code == 0 and (rung, seed, ckpt, kind) == ("nominal", DEV_BASE, None, "turn")
    assert isinstance(task, TurnTask) and task.prop_x == pytest.approx(4.3)
    assert ("Running: turn the tracks 14.0 degrees to the left (counter-clockwise from above) "
            "while propped; the bucket presses 4.30 m ahead; tilt 7.5 degrees") in out
    assert "The viewer was closed before the episode ended." in out


@pytest.mark.parametrize(("plan", "extra", "reason"), [
    (replace(TURN, task_type=TaskType.carry), {},
     "Only propping and turning can run in the simulator so far; this plan is a carry task."),
    (TURN, {"rung": "ground"}, "a planned task runs on level ground only"),
    (PROP, {"rung": "ground"}, "a planned task runs on level ground only"),
    (replace(TURN, target=DEMO_SCENE.marker("M4")), {}, "more than one propped turn covers"),
])
def test_a_plan_that_cannot_run_opens_no_window_and_exits_non_zero(capsys, plan, extra, reason):
    opened = []
    assert run_plan(plan, args(**extra), lambda *a: opened.append(a)) == 3 and not opened
    out = capsys.readouterr().out
    assert out.startswith("CANNOT RUN: ") and reason in out


@pytest.mark.parametrize(("plan", "kind", "trained"), [(TURN, "turn", "prop"),
                                                        (PROP, "prop", "turn")])
def test_a_checkpoint_runs_only_the_task_it_was_trained_on(capsys, tmp_path, plan, kind, trained):
    opened = []
    wrong = checkpoint(tmp_path, trained)
    assert run_plan(plan, args(checkpoint=wrong), lambda *a: opened.append(a)) == 3
    assert not opened and (f"the checkpoint was trained on the {trained} task, not {kind}"
                           in capsys.readouterr().out)
    right = checkpoint(tmp_path, kind)
    assert run_plan(plan, args(checkpoint=right), lambda *a: opened.append(a) or [{}, {}]) == 0
    assert [(a[2], a[4]) for a in opened] == [(right, kind)]
