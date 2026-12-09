"""Offscreen PNG frames of one play episode: a tile per controller on the same seed and machine,
each with its caption, its result and its commanded and measured tilt, under a header naming the
drawn machine and the playback speed. Each tile renders its controller's own one-machine scene."""

from __future__ import annotations

import itertools
import math
import textwrap
from pathlib import Path

import mujoco
import numpy as np

from hma.hydraulics.params import NOMINAL
from hma.machine.model import STEEL_FRICTION
from hma.machine.render import apply_look, default_camera, draw_hydraulics, view_option, write_png
from hma.train.evaluate import machine_columns
from hma.train.scene import PropScene
from hma.train.screen import CARD, FONT, GRID, Trace, _value, figure, speed_text

FRAME_SIZE = (1280, 720)
HEADER = 48
COLUMNS = 2
VIEW = 0.6
HEADER_CARD = {"delay": "valve delay", "lag": "lag", "deadband": "dead zone"}
CLOSER = 0.7
CAPTION_WRAP = 30
RESULT_WRAP = 36


def caption(config: dict | None, calibrated: bool = False) -> str:
    if config is None:
        return "calibrated base alone, no training" if calibrated else "baseline: scripted tracker"
    trained = f"{config.get('timesteps', 0) / 1e6:.1f}M steps of training"
    if config["calibrated_base"]:
        return f"after calibration, with {trained}"
    for key, name in (("told_base", "told base"), ("centred_base", "centred base")):
        if config[key]:
            return f"{name}, {trained}"
    return f"after {trained}"


def verdict(scene: PropScene, info: dict | None) -> str:
    if info is None:
        return "running"
    if info["passed"]:
        return "PASS"
    reasons = scene.reasons(info)
    return "\n".join(textwrap.wrap("FAIL: " + reasons[0], RESULT_WRAP)
                     + [line for reason in reasons[1:]
                        for line in textwrap.wrap(reason, RESULT_WRAP)])


def header_text(scene: PropScene) -> str:
    if scene.rung == "nominal":
        return "standard machine"
    values = machine_columns(scene.machines[0], scene.frictions[0])
    nominal = machine_columns(NOMINAL, STEEL_FRICTION[0])
    shown = [(HEADER_CARD[c], _value(values[c], s, u), _value(nominal[c], s, u))
             for _, c, s, u in CARD if c in HEADER_CARD]
    return (f"drawn machine {int(scene.seeds[0]):,}: "
            + ", ".join(f"{name} {value}" for name, value, _ in shown)
            + " (standard " + ", ".join(standard for *_, standard in shown) + ")")


def tiles(count: int) -> tuple[int, int, int, int]:
    width, height = FRAME_SIZE
    rows = math.ceil(count / COLUMNS)
    return width // COLUMNS, (height - HEADER) // rows, rows, COLUMNS


class Tile:
    def __init__(self, scene: PropScene, width: int, height: int):
        self.scene, self.trace, self.fig = scene, Trace(scene), None
        model = scene.model
        model.vis.global_.offwidth, model.vis.global_.offheight = FRAME_SIZE
        self.camera, self.option = default_camera(model, scene.data), view_option()
        self.camera.distance *= CLOSER
        self.view = mujoco.MjvScene(model, maxgeom=10000)
        apply_look(self.view)
        self.context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.context)
        self.rect = mujoco.MjrRect(0, 0, width, height)
        self.scene_rect = mujoco.MjrRect(0, 0, int(VIEW * width), height)
        self.plot_rect = mujoco.MjrRect(self.scene_rect.width, 0,
                                        width - self.scene_rect.width, height)
        self.rgb = np.empty((height, width, 3), np.uint8)

    def draw(self, label: str, info: dict | None) -> np.ndarray:
        model, data = self.scene.model, self.scene.data
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.context)
        mujoco.mjv_updateScene(model, data, self.option, None, self.camera,
                               mujoco.mjtCatBit.mjCAT_ALL, self.view)
        draw_hydraulics(model, data, self.view)
        mujoco.mjr_render(self.scene_rect, self.view, self.context)
        mujoco.mjr_overlay(FONT, GRID.mjGRID_TOPLEFT, self.scene_rect,
                           textwrap.fill(label, CAPTION_WRAP), "", self.context)
        mujoco.mjr_overlay(FONT, GRID.mjGRID_BOTTOMLEFT, self.scene_rect,
                           verdict(self.scene, info), "", self.context)
        mujoco.mjr_rectangle(self.plot_rect, 0.0, 0.0, 0.0, 1.0)
        if self.fig is None:
            self.fig = figure(self.trace, "tilt", True)
            self.fig.gridsize[0] = 2
        self.fig = figure(self.trace, "tilt", True, self.fig)
        mujoco.mjr_figure(self.plot_rect, self.fig, self.context)
        mujoco.mjr_readPixels(self.rgb, None, self.rect, self.context)
        return np.flipud(self.rgb)

    def banner(self, text: str, speed: float, width: int) -> np.ndarray:
        rect = mujoco.MjrRect(0, 0, width, HEADER)
        rgb = np.empty((HEADER, width, 3), np.uint8)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.context)
        mujoco.mjr_rectangle(rect, 0.0, 0.0, 0.0, 1.0)
        mujoco.mjr_overlay(FONT, GRID.mjGRID_LEFT, rect, text, "", self.context)
        mujoco.mjr_overlay(FONT, GRID.mjGRID_RIGHT, rect, speed_text(speed), "", self.context)
        mujoco.mjr_readPixels(rgb, None, rect, self.context)
        return np.flipud(rgb)


def write_frames(out: Path, steps, labels: list[str],
                 speed: float = 1.0) -> tuple[list, list, int]:
    scenes, outcomes = next(steps)
    width, height, rows, columns = tiles(len(scenes))
    gl = mujoco.GLContext(*FRAME_SIZE)
    gl.make_current()
    views = []
    try:
        views = [Tile(scene, width, height) for scene in scenes]
        frame = np.zeros((HEADER + rows * height, columns * width, 3), np.uint8)
        frame[:HEADER] = views[0].banner(header_text(scenes[0]), speed, columns * width)
        out.mkdir(parents=True, exist_ok=True)
        for index in itertools.count():
            for i, (view, label, info) in enumerate(zip(views, labels, outcomes, strict=True)):
                view.trace.add()
                row, column = divmod(i, columns)
                top = HEADER + row * height
                frame[top:top + height, column * width:(column + 1) * width] = view.draw(label,
                                                                                         info)
            write_png(out / f"{index:05d}.png", frame)
            if None not in outcomes:
                return scenes, outcomes, index + 1
            scenes, outcomes = next(steps)
    finally:
        for view in views:
            view.context.free()
        gl.free()
