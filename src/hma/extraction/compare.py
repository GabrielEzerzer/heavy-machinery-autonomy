"""Compare two frozen policies on matched development exercises, retaining each recording."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from stable_baselines3 import PPO

from hma.extraction.control import REACH_RANGE, READY, ROW
from hma.extraction.evaluation import audit
from hma.extraction.exercise import DECISIONS, Exercises
from hma.extraction.reach import FPS, Reach
from hma.extraction.train import digest


@torch.no_grad()
def mean(model, obs):
    if model is None:
        return obs[:3].copy()
    tensor = model.policy.obs_to_tensor(obs)[0]
    return model.policy.get_distribution(tensor).distribution.mean[0].numpy()


def opposite_goals(model, obs, control):
    checks = []
    for axis, sign in ((i, s) for i in range(3) for s in (-1, 1)):
        test = obs.copy()
        test[axis] = sign * 0.5
        raw = mean(model, test)
        checks.append(
            dict(
                axis=axis,
                sign=sign,
                joint=control.joint.tolist(),
                error_rad=(test[:3] * REACH_RANGE).tolist(),
                mean=raw.tolist(),
                command=control.command(raw.clip(-1, 1))[1:4].tolist(),
                proportional=control.command(test[:3].clip(-1, 1))[1:4].tolist(),
            )
        )
        test[11 : 11 + ROW * FPS] = 0
        checks[-1]["without_history"] = mean(model, test).tolist()
    return checks


def evaluate(model, env, case):
    env.cases = iter([case])
    obs, _ = env.reset()
    opposite = opposite_goals(model, obs, env.control)
    lower = np.zeros(3, int)
    upper = np.zeros(3, int)
    clipped = np.zeros(3, int)
    for _ in range(FPS):
        raw = mean(model, obs)
        action = raw.clip(-1, 1)
        command = env.control.command(action)[1:4]
        lower += command <= READY - REACH_RANGE
        upper += command >= READY + REACH_RANGE
        clipped += raw != action
        env.log("policy", case=case, mean=raw.tolist(), action=action.tolist())
        obs, _, _, _, _ = env.step(action)
    archive = env.path / f"case-{case}.npz"
    with np.load(archive) as data:
        summary = json.loads(data["w0_summary"].item())
    return dict(
        case=case,
        opposite=opposite,
        lower=lower.tolist(),
        upper=upper.tolist(),
        clipped=clipped.tolist(),
        initial_rad=env.initial,
        final_rad=env.distance(),
        sha256=digest(archive),
        inspect=summary["inspect_contact"],
        cut_kg=summary["cut_kg"],
        tilt_rad=summary["peak_tilt_rad"],
    )


def evaluate_cut(model, env, case, site):
    env.cases = iter([(case, site)])
    obs, _ = env.reset()
    for _ in range(DECISIONS):
        obs, _, _, _, _ = env.step(mean(model, obs).clip(-1, 1))
    archive = env.path / f"case-{case}.npz"
    return dict(
        site=site, case=case, sha256=digest(archive), observed=env.result, audit=audit(archive)
    )


def decide(report, stage):
    reference, candidate = report["incumbent"], report["candidate"]
    pairs = list(zip(reference["trials"], candidate["trials"], strict=True))
    for a, b in pairs:
        if a["inspect"] or b["inspect"] or a["cut_kg"] or b["cut_kg"]:
            return "inspect", f"unexpected contact on {a['case']}"
    if stage == "extract":
        for policy in (reference, candidate):
            audit_row = policy["cut"]["audit"]
            if (
                audit_row["inspect_contact"]
                or max(audit_row["overdig_m"], audit_row["outside_m"]) > 0.05
            ):
                return "inspect", "extraction limit"
    better = False
    for a, b in pairs:
        delta = b["final_rad"] - a["final_rad"]
        if delta > 0.003:
            return "retain", f"regressed on {a['case']}"
        if max(b["lower"] + b["upper"]) >= FPS // 2:
            return "retain", f"persistent clamping on {a['case']}"
        better |= delta < -0.003
    if stage == "extract":
        a, b = reference["cut"], candidate["cut"]
        better = (
            b["observed"]["status"] == "measurable"
            and b["audit"]["carried_kg"] > 0
            and b["audit"]["residual_m3"] < a["audit"]["residual_m3"]
        )
    if better:
        return "advance", "improved without a measured regression"
    return "retain", "no eligible gain"


def compare(path, incumbent, candidate, cases, dx=0.1, hz=256, rejected=None, stage="reach"):
    if not cases or len(set(cases)) != len(cases):
        raise ValueError("Expected distinct development cases")
    path.mkdir(parents=True)
    torch.set_num_threads(1)
    report = dict(dx=dx, hz=hz, cases=cases, decision="incomplete")
    cls = Exercises if stage == "extract" else Reach
    env = cls(path, monotonic() + 900, dx=dx, hz=hz, record=True, stage=stage)
    try:
        policies = {"incumbent": incumbent, "candidate": candidate, "proportional": None}
        if rejected:
            policies["rejected"] = rejected
        for role, policy in policies.items():
            model = PPO.load(policy, device="cpu") if policy else None
            env.path = path / role
            env.path.mkdir()
            rows = []
            report[role] = dict(sha256=digest(policy) if policy else None, trials=rows)
            for case in cases:
                rows.append(evaluate(model, env, case))
            if stage == "extract" and model is not None:
                report[role]["cut"] = evaluate_cut(model, env, max(cases) + 1, 19)
        report["decision"], report["reason"] = decide(report, stage)
    except BaseException as error:
        report["reason"] = f"{type(error).__name__} {error}"
        env.stop(report["reason"])
        raise
    finally:
        env.close()
        (path / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        print(report["decision"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("incumbent", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--rejected", type=Path)
    parser.add_argument("--stage", choices=("reach", "mixed", "extract"), default="reach")
    parser.add_argument("--cases", type=int, nargs="+", default=[23, 37, 41, 53, 71, 79])
    parser.add_argument("--dx", type=float, default=0.1)
    parser.add_argument("--hz", type=int, default=256)
    compare(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
