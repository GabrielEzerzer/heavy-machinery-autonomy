# From an approved turn plan to the turning environment's task, or a plain reason it cannot run.
# The plan sets the prop distance and the signed turn (counter-clockwise from above is positive);
# every other value is the middle of the range the turning controller was trained on.
from __future__ import annotations

import math

from hma.task.checks import Plan, turn_headings
from hma.task.prop import CannotRun, arm_follows, drives_first, level_ground, prop_distance
from hma.task.scene import Scene
from hma.task.spec import TaskType
from hma.train.task import TURN_SHAPE, TurnSettings, TurnTask


def middle(span: tuple[float, float]) -> float:
    return (span[0] + span[1]) / 2


def turn_step(plan: Plan) -> float:
    return math.radians(turn_headings(plan)[-1] - plan.stand.heading_deg)


def turn_task(plan: Plan, scene: Scene, seed: int,
              settings: TurnSettings | None = None) -> TurnTask:
    s = settings or TurnSettings()
    if plan.task_type is not TaskType.turn:
        raise CannotRun(f"This is a {plan.task_type.value} plan, not a turn plan.")
    drives_first(plan, "turning")
    step = turn_step(plan)
    lo, hi = (math.degrees(x) for x in s.heading)
    size = abs(math.degrees(step))
    if size > hi:
        raise CannotRun(
            f"A turn of {size:.1f} degrees is more than one propped turn covers: the turning "
            f"controller was trained on turns of {lo:g} to {hi:g} degrees, and a larger turn is "
            "not split into several."
        )
    if size < lo:
        raise CannotRun(
            f"A turn of {size:.1f} degrees is less than the {lo:g} to {hi:g} degrees the turning "
            "controller was trained on."
        )
    distance = prop_distance(plan, s.prop_x, "turning controller")
    level_ground(plan, scene, "turning controller")
    settle, recentre = middle(s.settle), middle(s.recentre)
    turn = TURN_SHAPE * abs(step) / middle(s.rate)
    task = TurnTask(seed=seed, target=middle(s.target), ramp_up=middle(s.ramp),
                    hold=settle + turn, ramp_down=middle(s.ramp_down), prop_x=distance,
                    start_z=middle(s.lift), pitch=middle(s.pitch), attempts=1, rest=s.rest,
                    place=s.place, wait=s.wait, final=s.place + recentre + s.final,
                    heading=step, settle=settle, turn=turn, recentre=recentre)
    arm_follows(task, "turning")
    return task
