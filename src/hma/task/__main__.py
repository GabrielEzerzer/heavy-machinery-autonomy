# Command line: python -m hma.task "put the pallet of kerbstones at the near marker" [--run]
# Prints the specification and every check, asks the operator, then prints the plan or the refusal.
# With --run an approved prop or turn plan becomes a task shown in the viewer, baseline beside it.
from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Callable

from hma.task.body import MachineBody
from hma.task.cache import PlanCache
from hma.task.checks import CheckReport, Plan
from hma.task.model import CodexCliSource, ModelUnavailable, PlanSource
from hma.task.pipeline import plan_task
from hma.task.reach import MachineArm
from hma.task.scene import DEMO_SCENE
from hma.task.spec import TaskType


def ask_operator(plan: Plan) -> bool:
    print(f"\nProposed: {plan.describe()}")
    try:
        answer = input("Approve this plan? [y/N] ")
    except EOFError:
        return False
    return answer.strip().lower() in {"y", "yes"}


def print_report(report: CheckReport, from_cache: bool, seconds: float | None) -> None:
    print("Source: cache" if from_cache else f"Source: model ({seconds:.1f} s)")
    if report.spec is not None:
        print("Specification:")
        for key, value in report.spec.model_dump(mode="json").items():
            print(f"  {key}: {value}")
    print("Checks:")
    for number, result in enumerate(report.results, start=1):
        print(f"  {number}. {result.name}: {'pass' if result.passed else 'FAIL'} - {result.reason}")
    for warning in report.warnings:
        print(f"Warning: {warning}")


def running(task, kind: str) -> str:
    propping = (f"the bucket presses {task.prop_x:.2f} m ahead; tilt "
                f"{math.degrees(task.target):g} degrees, ramp up {task.ramp_up:g} s")
    if kind == "prop":
        return f"{propping}, hold {task.hold:g} s, ramp down {task.ramp_down:g} s"
    side = "left (counter-clockwise" if task.heading > 0 else "right (clockwise"
    return (f"turn the tracks {math.degrees(abs(task.heading)):.1f} degrees to the {side} from "
            f"above) while propped; {propping}, settle {task.settle:g} s, turn {task.turn:.1f} s, "
            f"ramp down {task.ramp_down:g} s, re-centre {task.recentre:g} s")


def run_plan(plan: Plan, args: argparse.Namespace, show: Callable | None) -> int:
    from hma.task.prop import CannotRun, prop_task
    from hma.task.turn import turn_task
    from hma.train.play import checkpoint_config, watch_checkpoint
    from hma.train.task import HELD_OUT_BASE, RUNGS, dev_seeds

    builders = {TaskType.prop: ("prop", prop_task), TaskType.turn: ("turn", turn_task)}
    seed = dev_seeds(1)[0] if args.machine_seed is None else args.machine_seed
    try:
        if seed >= HELD_OUT_BASE:
            raise CannotRun("held-out seeds are never played; give a development seed.")
        if RUNGS[args.rung].ground:
            raise CannotRun("The ground rung draws its own rough ground to fit its own task; a "
                            "planned task runs on level ground only, on the nominal or machines "
                            "rung.")
        if plan.task_type not in builders:
            raise CannotRun(f"Only propping and turning can run in the simulator so far; this "
                            f"plan is a {plan.task_type.value} task.")
        kind, build = builders[plan.task_type]
        task = build(plan, DEMO_SCENE, seed)
        if args.checkpoint:
            try:
                checkpoint_config(args.checkpoint, kind)
            except (OSError, ValueError) as err:
                raise CannotRun(f"The checkpoint cannot run this plan: {err}.") from err
    except CannotRun as err:
        print(f"CANNOT RUN: {err}")
        return 3
    print(
        f"Running: {running(task, kind)}; {args.rung} rung, machine seed {seed}; "
        f"baseline beside {args.checkpoint or 'the baseline'}."
    )
    outcomes = (show or watch_checkpoint)(args.rung, seed, args.checkpoint, task, kind)
    if None in outcomes:
        print("The viewer was closed before the episode ended.")
    return 0


def main(
    argv: list[str] | None = None,
    source: PlanSource | None = None,
    confirm: Callable[[Plan], bool] = ask_operator,
    show: Callable | None = None,
) -> int:
    parser = argparse.ArgumentParser(prog="python -m hma.task")
    parser.add_argument("instruction", help="plain-English instruction")
    parser.add_argument("--cache", help="folder of cached plans (default: a user cache folder)")
    parser.add_argument("--model", help="model name for the Codex CLI (default: its own setting)")
    parser.add_argument("--run", action="store_true",
                        help="after approval, show the plan in the viewer (propping and turning)")
    parser.add_argument("--checkpoint",
                        help="with --run: a checkpoint trained on the plan's task "
                             "(default: baseline twice)")
    parser.add_argument("--rung", choices=("nominal", "machines", "ground"), default="nominal",
                        help="with --run: one nominal machine, or one drawn from --machine-seed; "
                             "a planned task cannot run on the ground rung")
    parser.add_argument("--machine-seed", type=int,
                        help="with --run: a development seed (default: the first one)")
    args = parser.parse_args(argv)

    print(f"Instruction: {args.instruction}")
    try:
        outcome = plan_task(
            args.instruction,
            scene=DEMO_SCENE,
            source=source or CodexCliSource(model=args.model),
            cache=PlanCache(args.cache),
            reach=MachineArm(),
            body=MachineBody(),
            confirm=confirm,
            on_validated=print_report,
        )
    except (ModelUnavailable, ValueError) as err:
        print(f"No plan: {err}")
        return 2
    report = outcome.report
    if len(report.results) == 6:
        result = report.results[-1]
        print(f"  6. {result.name}: {'pass' if result.passed else 'FAIL'} - {result.reason}")
    if report.approved:
        print(f"APPROVED: {report.plan.describe()}")
        return run_plan(report.plan, args, show) if args.run else 0
    refusal = report.refusal
    print(f"REFUSED at {refusal.name}: {refusal.reason}" if refusal else "REFUSED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
