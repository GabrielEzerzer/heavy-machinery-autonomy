"""Compare two frozen policies on matched development exercises, retaining each recording."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from stable_baselines3 import PPO

from hma.extraction.control import REACH_RANGE, READY, ROW
from hma.extraction.reach import FPS, Reach
from hma.extraction.train import digest


@torch.no_grad()
def mean(model, obs):
    tensor = model.policy.obs_to_tensor(obs)[0]
    return model.policy.get_distribution(tensor).distribution.mean[0].numpy()


def opposite_goals(model, obs, control):
    checks = []
    for sign in (-1, 1):
        test = obs.copy()
        test[:3] = sign * 0.5
        raw = mean(model, test)
        checks.append(
            dict(
                error_rad=(test[:3] * REACH_RANGE).tolist(),
                mean=raw.tolist(),
                command=control.command(raw.clip(-1, 1))[1:4].tolist(),
                proportional=control.command(test[:3])[1:4].tolist(),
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


def compare(path, incumbent, candidate, cases, dx=0.1, hz=256):
    path.mkdir(parents=True)
    torch.set_num_threads(1)
    report = dict(dx=dx, hz=hz, cases=cases, decision="incomplete")
    env = Reach(path, monotonic() + 600, dx=dx, hz=hz, record=True)
    try:
        for role, policy in (("incumbent", incumbent), ("candidate", candidate)):
            model = PPO.load(policy, device="cpu")
            env.path = path / role
            env.path.mkdir()
            rows = []
            report[role] = dict(sha256=digest(policy), trials=rows)
            for case in cases:
                rows.append(evaluate(model, env, case))
        better = False
        for a, b in zip(report["incumbent"]["trials"], report["candidate"]["trials"], strict=True):
            if a["inspect"] or b["inspect"] or a["cut_kg"] or b["cut_kg"]:
                report["decision"] = "inspect"
                return
            delta = b["final_rad"] - a["final_rad"]
            if delta > 0.003:
                report["decision"] = "retain"
                return
            better |= delta < -0.003
        report["decision"] = "advance" if better else "retain"
    except BaseException as error:
        env.stop(f"{type(error).__name__} {error}")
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
    parser.add_argument("--cases", type=int, nargs="+", default=[23, 37, 41, 53, 71, 79])
    parser.add_argument("--dx", type=float, default=0.1)
    parser.add_argument("--hz", type=int, default=256)
    compare(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
