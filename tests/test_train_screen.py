"""The demo screen's text is built from the approved plan and the seed without a window: the plan
block, the machine's card with the scorer's own columns, who is who with each result, and plots
that hold the commanded and measured tilt (and heading for a turn) decision by decision."""

import hashlib
import json
import math

import mujoco
import numpy as np
import pytest

from conftest import task_json
from hma.task.__main__ import DEMO_CONTROLLERS, DEMO_MACHINES, main
from hma.train.evaluate import episode_row
from hma.train.play import episodes
from hma.train.scene import PropScene
from hma.train.screen import BASELINE, CARD, TRAINED, Screen, card_values, result_text

CARD_TEXT = ("machine 2 of 5\navg valve delay\navg valve lag\navg dead zone\nsensor latency\n"
             "counterweight\navg link mass\nseal friction\ntrack friction",
             "this (standard)\n189 ms (50 ms)\n294 ms (100 ms)\n10% (0%)\n85 ms (0 ms)\n"
             "1.07 (1.00)\n1.05 (1.00)\n1.18 (1.00)\n0.50 (0.50)")
CHECKS = "schema, fields and\nranges, reach, safety\nrules, path, operator\nconfirmation"


def screen_texts(tmp_path, argv, fields, kind):
    folder = tmp_path / kind
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"mode": "residual", "scale": 0.3,
                                                    "task": kind}), encoding="utf-8")
    (folder / "model.zip").write_bytes(b"weights")
    shown = []

    def show(rung, seed, checkpoint, task, kind, briefing):
        scenes, outcomes = next(episodes(rung, seed, task=task, kind=kind))
        shown.append(Screen(scenes, checkpoint is not None, briefing).texts(outcomes, 1.0))
        return [None, None]

    assert main(["the typed instruction", "--run", "--checkpoint", str(folder), "--cache",
                 str(tmp_path / "cache"), *argv], source=lambda i, s: task_json(**fields),
                confirm=lambda plan: True, show=show) == 0
    ((plan, card, baseline, trained),) = shown
    return plan[2:], card[2:], baseline[2], trained[2]


@pytest.mark.parametrize(("fields", "kind", "plan"), [
    ({"task_type": "prop", "hold_s": 5}, "prop",
     "prop the machine on its\nbucket, hold 5 s, set\ndown"),
    ({"task_type": "turn", "marker_id": "M2"}, "turn",
     "prop on the bucket, turn\nthe tracks 14 degrees to\nface the far marker\n(M2), set down"),
])
def test_the_screen_shows_the_plan_the_machine_and_who_is_who(capsys, tmp_path, fields, kind,
                                                               plan):
    shown = screen_texts(tmp_path, ["--machine", "2"], fields, kind)
    lines = plan.count("\n")
    assert DEMO_CONTROLLERS[kind][1] == plan.replace("\n", " ")
    assert shown[0] == ("asked\nplan\n" + "\n" * lines + "from\npassed\n\n\n\nspeed",
                        f'"the typed instruction"\n{plan}\nthe model\n{CHECKS}\nreal time')
    assert shown[1] == CARD_TEXT
    assert shown[2] == "baseline: scripted tracker, no\nstability aid\nrunning"
    assert shown[3] == "trained controller\nrunning"


@pytest.mark.parametrize(("hold", "note"), [
    (5, "\nchecked beforehand to pass on all 5 machines"), (6, "")])
def test_only_the_checked_controller_on_the_checked_plan_is_said_to_pass_on_the_five(
        tmp_path, monkeypatch, hold, note):
    monkeypatch.setattr("hma.task.__main__.DEMO_CONTROLLERS", {"prop": (
        hashlib.sha256(b"weights").hexdigest(),
        "prop the machine on its bucket, hold 5 s, set down")})
    shown = screen_texts(tmp_path, ["--machine", "2"], {"task_type": "prop", "hold_s": hold},
                         "prop")
    assert shown[3] == f"trained controller{note}\nrunning"


def test_without_a_plan_or_checkpoint_the_screen_shows_the_standard_machine_and_two_baselines():
    scenes, outcomes = next(episodes("nominal", DEMO_MACHINES[0]))
    plan, card, baseline, second = Screen(scenes, False).texts(outcomes, 0.62)
    assert plan[2:] == ("speed", "0.62 times real time")
    assert card[2:] == ("standard machine", "")
    assert baseline[2] == "baseline: scripted tracker, no\nstability aid\nrunning"
    assert second[2] == "baseline: scripted tracker, no stability aid\nrunning"


def test_the_card_shows_the_columns_the_scorer_writes_for_the_same_seed():
    scene = PropScene(1, "machines")
    scene.reset(0, DEMO_MACHINES[1])
    row = episode_row(scene, 0, {}, "baseline")
    assert card_values(scene) == {column: row[column] for _, column, *_ in CARD}


class Reasons:
    def reasons(self, info):
        return info["reasons"]


@pytest.mark.parametrize(("info", "shown"), [
    ({"passed": True}, f"{TRAINED}\nPASS"),
    ({"passed": False, "reasons": ["landing 0.31 m/s"]}, f"{TRAINED}\nFAIL: landing 0.31 m/s"),
    ({"passed": False, "reasons": ["tilt error 3.1 deg over 2.0", "a", "b"]},
     f"{TRAINED}\nFAIL: tilt error 3.1 deg over\n2.0\nand 2 more, listed in the\nterminal"),
])
def test_each_result_stays_on_screen_with_its_first_reason(info, shown):
    assert result_text(TRAINED, Reasons(), info) == shown
    assert result_text(BASELINE, Reasons(), None).endswith("\nrunning")


@pytest.mark.parametrize(("kind", "series"), [("prop", 2), ("turn", 4)])
def test_the_plots_hold_the_commanded_and_measured_tilt_decision_by_decision(kind, series):
    steps = episodes("machines", DEMO_MACHINES[0], kind=kind)
    scenes, _ = next(steps)
    screen = Screen(scenes, False)
    commanded, measured = [], []
    for _ in range(25):
        scenes, _ = next(steps)
        screen.record()
        screen.record()
        tilt = np.degrees(scenes[1].tilt(0))
        commanded.append(tilt[0])
        measured.append(tilt[1])
    trace = screen.traces[1]
    assert len(trace.series) == series and len(trace.time) == 26
    assert trace.time[-1] == pytest.approx(25 * scenes[1].period)
    np.testing.assert_allclose(trace.series[0][1:], commanded)
    np.testing.assert_allclose(trace.series[1][1:], measured)
    if kind == "turn":
        assert math.isclose(trace.series[2][0], 0.0, abs_tol=1e-9)
    _, (_, figure) = screen.plots(mujoco.MjrRect(0, 0, 1280, 720))
    assert figure.linepnt[0] == figure.linepnt[1] == 26
    np.testing.assert_allclose(figure.linedata[1][1:52:2], trace.series[1], rtol=1e-6)
