"""One propping or turning episode in the interactive viewer, the baseline and a second controller
side by side, or as offscreen PNG frames of the baseline and any number of controllers. All run on
the same seed and task, each in its own one-machine scene, and each stops once it ends."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import mujoco
import numpy as np

from hma.machine.model import MACHINE_SPACING, machine_prefix
from hma.machine.render import draw_hydraulics, set_up_viewer
from hma.train.frames import caption, write_frames
from hma.train.scene import PropScene
from hma.train.screen import BASELINE, CALIBRATED, TRAINED, Briefing, Screen, speed_text
from hma.train.task import HELD_OUT_BASE, Settings, Task
from hma.train.turn import TASKS

SIZES = {int(mujoco.mjtJoint.mjJNT_FREE): 7, int(mujoco.mjtJoint.mjJNT_BALL): 4}
BASELINE_RUN = (None, "residual", None)
NAMES = {BASELINE: "baseline", TRAINED: "trained", CALIBRATED: "calibrated base"}


def episodes(rung: str, seed: int, controllers: list[tuple] | tuple = (BASELINE_RUN,),
             task: Task | None = None,
             kind: str = "prop") -> Iterator[tuple[list[PropScene], list]]:
    if seed >= HELD_OUT_BASE:
        raise ValueError("held-out seeds are never played")
    scenes = [TASKS[kind](1, rung)] + [TASKS[kind](1, rung, mode, settings)
                                       for _, mode, settings in controllers]
    policies = [None] + [policy for policy, *_ in controllers]
    obs = [scene.reset(0, seed, task)[None] for scene in scenes]
    outcomes: list[dict | None] = [None] * len(scenes)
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


def report(labels: list[str], scenes: list[PropScene], outcomes: list[dict]) -> None:
    for label, scene, info in zip(labels, scenes, outcomes, strict=True):
        print(summary(label, info, scene), flush=True)


def watch(rung: str, seed: int, policy=None, mode: str = "residual",
          settings: Settings | None = None, task: Task | None = None,
          kind: str = "prop", briefing: Briefing | None = None) -> list[dict]:
    import mujoco.viewer

    steps = episodes(rung, seed, [(policy, mode, settings)], task, kind)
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
            set_up_viewer(viewer, display.model, display.data)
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
                report([NAMES[label] for label in screen.labels], scenes, outcomes)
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


def controller(checkpoint: str | None, kind: str, calibrated: bool = False) -> tuple:
    from hma.train.evaluate import config_settings, load_policy, on_calibrated_base

    if not checkpoint:
        settings = TASKS[kind].settings_type(calibrated_base=True) if calibrated else None
        return None, "residual", settings, caption(None, calibrated)
    config = checkpoint_config(checkpoint, kind)
    if calibrated:
        config = on_calibrated_base(config)
    return (load_policy(Path(checkpoint)), config["mode"], config_settings(config, kind),
            caption(config))


def watch_checkpoint(rung: str, seed: int, checkpoint: str | None = None,
                     task: Task | None = None, kind: str = "prop",
                     briefing: Briefing | None = None, calibrated: bool = False) -> list[dict]:
    policy, mode, settings, _ = controller(checkpoint, kind, calibrated)
    return watch(rung, seed, policy, mode, settings, task, kind, briefing)


def write_lineup(out: Path, rung: str, seed: int, checkpoints: list[str | None],
                 calibrated: list[bool], kind: str = "prop", speed: float = 1.0) -> list[dict]:
    runs = [controller(checkpoint, kind, flag)
            for checkpoint, flag in zip(checkpoints, calibrated, strict=True)]
    labels = [caption(None)] + [run[3] for run in runs]
    steps = episodes(rung, seed, [run[:3] for run in runs], None, kind)
    scenes, outcomes, count = write_frames(out, steps, labels, speed)
    report(labels, scenes, outcomes)
    print(f"wrote {count} frames to {out}; play them at {speed / scenes[0].period:g} frames per "
          f"second for {speed_text(speed)}", flush=True)
    return outcomes
