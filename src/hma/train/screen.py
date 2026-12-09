"""The demo screen over the viewer: the plan, the machine's card, who is who with each result, a
plot per controller of commanded and measured tilt (and heading for a turn) and the playback speed,
built as overlay texts and figures so the viewer and an offscreen renderer draw the same frame."""

from __future__ import annotations

import math
import textwrap
from dataclasses import dataclass

import mujoco
import numpy as np

from hma.hydraulics.params import NOMINAL
from hma.machine.model import STEEL_FRICTION
from hma.train.evaluate import machine_columns
from hma.train.scene import PropScene, _wrap
from hma.train.turn import TurnScene, _heading

BASELINE = "baseline: scripted tracker, no stability aid"
TRAINED = "trained controller"
CALIBRATED = "calibrated base alone, no trained correction"
CALIBRATED_TRAINED = "calibrated base with a trained correction"
TITLES = {BASELINE: "baseline", TRAINED: "trained controller", CALIBRATED: "calibrated base",
          CALIBRATED_TRAINED: "calibrated base and correction"}
FONT = mujoco.mjtFont.mjFONT_NORMAL
GRID = mujoco.mjtGridPos
CARD = (("avg valve delay", "delay", 1000.0, " ms"), ("avg valve lag", "lag", 1000.0, " ms"),
        ("avg dead zone", "deadband", 100.0, "%"),
        ("sensor latency", "sensor_latency", 1000.0, " ms"),
        ("counterweight", "counterweight", 1.0, ""), ("avg link mass", "link_mass", 1.0, ""),
        ("seal friction", "seal_friction", 1.0, ""), ("track friction", "friction", 1.0, ""))
LINES = (("commanded", (1.0, 1.0, 1.0)), ("measured tilt", (1.0, 0.55, 0.1)),
         ("", (1.0, 1.0, 1.0)), ("measured heading", (0.2, 0.9, 0.5)))
PLAN_WRAP, RESULT_WRAP = 24, 30
FIGURES = ((0.285, 0.012, 0.40, 0.31), (0.30, 0.50, 0.32, 0.485))


@dataclass(frozen=True)
class Briefing:
    instruction: str
    plan: str
    checks: tuple[tuple[str, bool], ...]
    source: str
    machine: int | None = None
    machines: int = 0
    checked: bool = False


def readings(scene: PropScene) -> tuple[float, ...]:
    commanded, measured = np.degrees(scene.tilt(0))
    if not isinstance(scene, TurnScene):
        return float(commanded), float(measured)
    heading = float(_wrap(_heading(scene._base_rot()[0]) - scene.heading0[0]))
    goal = scene.tasks[0].heading_at(scene.k[0] * scene.period)
    return float(commanded), float(measured), math.degrees(goal), math.degrees(heading)


class Trace:
    def __init__(self, scene: PropScene):
        self.scene, self.time, self.k = scene, [], None
        self.series = [[] for _ in readings(scene)]

    def add(self) -> None:
        k = int(self.scene.k[0])
        if k == self.k:
            return
        self.k = k
        self.time.append(k * self.scene.period)
        for series, value in zip(self.series, readings(self.scene), strict=True):
            series.append(value)


def labels(trained: bool, calibrated: bool = False) -> tuple[str, str]:
    if calibrated:
        return BASELINE, CALIBRATED_TRAINED if trained else CALIBRATED
    return BASELINE, TRAINED if trained else BASELINE


def card_values(scene: PropScene) -> dict[str, float]:
    return machine_columns(scene.machines[0], scene.frictions[0])


def _rows(rows: list[tuple[str, str]], width: int) -> tuple[str, str]:
    names, values = [], []
    for name, value in rows:
        lines = textwrap.wrap(value, width) or [""]
        names += [name] + [""] * (len(lines) - 1)
        values += lines
    return "\n".join(names), "\n".join(values)


def speed_text(speed: float) -> str:
    return "real time" if 0.95 <= speed <= 1.05 else f"{round(speed, 2):g} times real time"


def plan_text(briefing: Briefing | None, speed: float) -> tuple[str, str]:
    rows = []
    if briefing is not None:
        passed = [name for name, ok in briefing.checks if ok]
        failed = [name for name, ok in briefing.checks if not ok]
        rows = [("asked", f'"{briefing.instruction}"'), ("plan", briefing.plan),
                ("from", f"the {briefing.source}"), ("passed", ", ".join(passed))]
        rows += [("failed", ", ".join(failed))] if failed else []
    return _rows(rows + [("speed", speed_text(speed))], PLAN_WRAP)


def _value(value: float, scale: float, unit: str) -> str:
    return f"{value * scale:.{0 if unit else 2}f}{unit}"


def card_text(scene: PropScene, briefing: Briefing | None) -> tuple[str, str]:
    if scene.rung == "nominal":
        return "standard machine", ""
    title = (f"machine {briefing.machine} of {briefing.machines}"
             if briefing is not None and briefing.machine else f"machine {int(scene.seeds[0])}")
    values = card_values(scene)
    nominal = machine_columns(NOMINAL, STEEL_FRICTION[0])
    names = [title] + [name for name, *_ in CARD]
    shown = ["this (standard)"] + [
        f"{_value(values[c], s, u)} ({_value(nominal[c], s, u)})" for _, c, s, u in CARD]
    return "\n".join(names), "\n".join(shown)


def result_text(label: str, scene: PropScene, info: dict | None, note: str = "",
                width: int = RESULT_WRAP) -> str:
    lines = textwrap.wrap(label, width) + textwrap.wrap(note, width)
    if info is None:
        return "\n".join(lines + ["running"])
    if info["passed"]:
        return "\n".join(lines + ["PASS"])
    reasons = scene.reasons(info)
    more = f"and {len(reasons) - 1} more, listed in the terminal" if len(reasons) > 1 else ""
    return "\n".join(lines + textwrap.wrap("FAIL: " + reasons[0], width)
                     + textwrap.wrap(more, width))


def _ticks(low: float, high: float) -> tuple[float, float, int]:
    low, high = 10.0 * math.floor(low / 10.0), 10.0 * math.ceil(high / 10.0)
    return low, high, round((high - low) / 10.0) + 1


def figure(trace: Trace, title: str, legend: bool,
           fig: mujoco.MjvFigure | None = None) -> mujoco.MjvFigure:
    if fig is None:
        fig = mujoco.MjvFigure()
        mujoco.mjv_defaultFigure(fig)
        task = trace.scene.tasks[0]
        step = math.degrees(getattr(task, "heading", 0.0))
        low, high = min(0.0, step) - 1.0, max(math.degrees(task.target), step) + 1.0
        high += (high - low) * ((0.7 if len(trace.series) == 2 else 1.0) if legend else 0.1)
        _, x_end, x_ticks = _ticks(0.0, task.length)
        y_low, y_high, y_ticks = _ticks(low, high)
        fig.range[0], fig.range[1] = (0.0, x_end), (y_low, y_high)
        fig.gridsize = (x_ticks, y_ticks)
        fig.title = f"{title}, degrees"
        fig.flg_legend, fig.flg_extend = int(legend), 0
        fig.linewidth = 3.0
        fig.xformat, fig.yformat = "%.0f s", "%.0f"
        fig.figurergba = (0.0, 0.0, 0.0, 0.55)
        fig.panergba = (0.0, 0.0, 0.0, 0.3)
        fig.legendrgba = (0.0, 0.0, 0.0, 0.0)
        for line, (name, rgb) in enumerate(LINES[:len(trace.series)]):
            fig.linename[line] = name
            fig.linergb[line] = rgb
    for line, series in enumerate(trace.series):
        n = min(len(series), mujoco.mjMAXLINEPNT)
        fig.linedata[line][0:2 * n:2] = trace.time[-n:]
        fig.linedata[line][1:2 * n:2] = series[-n:]
        fig.linepnt[line] = n
    return fig


def rect(viewport: mujoco.MjrRect, x: float, y: float, w: float, h: float) -> mujoco.MjrRect:
    return mujoco.MjrRect(int(viewport.left + x * viewport.width),
                          int(viewport.bottom + (1.0 - y - h) * viewport.height),
                          int(w * viewport.width), int(h * viewport.height))


class Screen:
    def __init__(self, scenes: list[PropScene], trained: bool, briefing: Briefing | None = None):
        self.scenes, self.briefing = scenes, briefing
        self.labels = labels(trained, scenes[1].settings.calibrated_base)
        self.traces = [Trace(scene) for scene in scenes]
        self.figures = [None, None]
        self.record()

    def record(self) -> None:
        for trace in self.traces:
            trace.add()

    def texts(self, outcomes: list, speed: float) -> list[tuple]:
        note = (f"checked beforehand to pass on all {self.briefing.machines} machines"
                if self.briefing is not None and self.briefing.checked else "")
        return [(FONT, GRID.mjGRID_TOPLEFT, *plan_text(self.briefing, speed)),
                (FONT, GRID.mjGRID_TOPRIGHT, *card_text(self.scenes[0], self.briefing)),
                (FONT, GRID.mjGRID_BOTTOMLEFT,
                 result_text(self.labels[0], self.scenes[0], outcomes[0]), ""),
                (FONT, GRID.mjGRID_BOTTOMRIGHT,
                 result_text(self.labels[1], self.scenes[1], outcomes[1], note, 46), "")]

    def plots(self, viewport: mujoco.MjrRect) -> list[tuple[mujoco.MjrRect, mujoco.MjvFigure]]:
        titles = [TITLES[label] for label in self.labels]
        self.figures = [figure(trace, title, legend, fig) for trace, title, legend, fig
                        in zip(self.traces, titles, (False, True), self.figures, strict=True)]
        return [(rect(viewport, *place), fig)
                for place, fig in zip(FIGURES, self.figures, strict=True)]
