"""One propping or turning episode in the interactive viewer: the baseline and a trained controller
on the same seed, side by side, on the task drawn from the seed or on a given one. Each runs in its
own one-machine scene and is not stepped again once it ends; a two-machine scene shows both."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import mujoco
import numpy as np

from hma.machine.model import MACHINE_SPACING, machine_prefix
from hma.machine.render import apply_look, default_camera, draw_hydraulics, view_option
from hma.train.scene import PropScene
from hma.train.screen import Briefing, Screen
from hma.train.task import HELD_OUT_BASE, Settings, Task
from hma.train.turn import TASKS

LABELS = ("baseline", "trained")
SIZES = {int(mujoco.mjtJoint.mjJNT_FREE): 7, int(mujoco.mjtJoint.mjJNT_BALL): 4}


def episodes(rung: str, seed: int, policy=None, mode: str = "residual",
             settings: Settings | None = None, task: Task | None = None,
             kind: str = "prop",
             privileged: bool = False) -> Iterator[tuple[list[PropScene], list]]:
    if seed >= HELD_OUT_BASE:
        raise ValueError("held-out seeds are never played")
    scenes = [TASKS[kind](1, rung), TASKS[kind](1, rung, mode, settings, privileged)]
    policies = [None, policy]
    obs = [scene.reset(0, seed, task)[None] for scene in scenes]
    outcomes: list[dict | None] = [None, None]
    yield scenes, outcomes
    while None in outcomes:
        for i, scene in enumerate(scenes):
            if outcomes[i] is not None:
                continue
            action = (policies[i](obs[i].astype(np.float32)) if policies[i]
                      else np.zeros((1, scene.actions)))
            obs[i], _, done, infos = scene.step(np.asarray(action, float))
            if done[0]:
                outcomes[i] = infos[0]
        yield scenes, outcomes


def summary(label: str, info: dict, scene: PropScene) -> str:
    verdict = "pass" if info["passed"] else "fail (" + "; ".join(scene.reasons(info)) + ")"
    turned = (f", heading {math.degrees(info['heading']):.2f} deg for a step of "
              f"{math.degrees(scene.tasks[0].heading):.2f} deg" if "heading" in info else "")
    return (f"{label}: {verdict}; hold share in band {info['hold_share']:.2f}, tilt error "
            f"{math.degrees(info['tilt_error']):.2f} deg, landing {info['landing']:.3f} m/s"
            + turned)


def mirror(display: PropScene, scenes: list[PropScene]):
    parts = []
    for slot, scene in enumerate(scenes):
        prefix, model = machine_prefix(slot), display.model
        for j in range(model.njnt):
            name = model.joint(j).name
            if not name.startswith(prefix):
                continue
            size = SIZES.get(int(model.jnt_type[j]), 1)
            start = int(model.jnt_qposadr[j])
            source = int(scene.model.joint(machine_prefix(0) + name[len(prefix):]).qposadr[0])
            shift = np.zeros(size)
            if size == 7:
                shift[1] = slot * MACHINE_SPACING
            parts.append((scene, slice(start, start + size), slice(source, source + size), shift))

    def copy() -> None:
        for scene, to, source, shift in parts:
            display.data.qpos[to] = scene.data.qpos[source] + shift
        mujoco.mj_forward(display.model, display.data)

    return copy


def watch(rung: str, seed: int, policy=None, mode: str = "residual",
          settings: Settings | None = None, task: Task | None = None,
          kind: str = "prop", briefing: Briefing | None = None,
          privileged: bool = False) -> list[dict]:
    import mujoco.viewer

    steps = episodes(rung, seed, policy, mode, settings, task, kind, privileged)
    scenes, outcomes = next(steps)
    screen = Screen(scenes, policy is not None, briefing)
    display = TASKS[kind](2, rung)
    for slot in range(2):
        display.reset(slot, seed, task)
    copy = mirror(display, scenes)
    copy()
    before = set(threading.enumerate())
    with mujoco.viewer.launch_passive(display.model, display.data, show_left_ui=False,
                                      show_right_ui=False) as viewer:
        with viewer.lock():
            camera = default_camera(display.model, display.data)
            viewer.cam.lookat[:] = camera.lookat
            viewer.cam.distance, viewer.cam.azimuth = camera.distance, camera.azimuth
            viewer.cam.elevation = camera.elevation
            option = view_option()
            viewer.opt.sitegroup[:] = option.sitegroup
            viewer.opt.flags[:] = option.flags
            apply_look(viewer.user_scn)
        start, frames, speed = time.perf_counter(), 0, 1.0
        while viewer.is_running():
            running = None in outcomes
            if running:
                scenes, outcomes = next(steps)
                screen.record()
                if frames:
                    speed = min(1.0, frames * scenes[0].period / (time.perf_counter() - start))
            with viewer.lock():
                if running:
                    copy()
                viewer.user_scn.ngeom = 0
                draw_hydraulics(display.model, display.data, viewer.user_scn)
            viewer.set_texts(screen.texts(outcomes, speed))
            viewer.set_figures(screen.plots(viewer.viewport))
            viewer.sync()
            if running and None not in outcomes:
                for label, scene, info in zip(LABELS, scenes, outcomes, strict=True):
                    print(summary(label, info, scene), flush=True)
            frames += 1
            ahead = start + frames * scenes[0].period - time.perf_counter()
            if ahead > 0:
                time.sleep(ahead)
    for thread in set(threading.enumerate()) - before:
        thread.join()
    return outcomes


def checkpoint_config(checkpoint: str, kind: str) -> dict:
    from hma.train.evaluate import read_config

    config = read_config(Path(checkpoint))
    trained = config.get("task") or "prop"
    if trained != kind:
        raise ValueError(f"the checkpoint was trained on the {trained} task, not {kind}")
    return config


def watch_checkpoint(rung: str, seed: int, checkpoint: str | None = None,
                     task: Task | None = None, kind: str = "prop",
                     briefing: Briefing | None = None) -> list[dict]:
    if not checkpoint:
        return watch(rung, seed, task=task, kind=kind, briefing=briefing)
    from hma.train.evaluate import load_policy

    config = checkpoint_config(checkpoint, kind)
    return watch(rung, seed, load_policy(Path(checkpoint)), config["mode"],
                 TASKS[kind].settings_type(scale=config["scale"], smoothing=config["smoothing"]),
                 task, kind, briefing, bool(config.get("privileged")))
