"""One bounded PPO experiment. Checkpoints exist only between whole assignments."""

import argparse
import json
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.logger import Logger
from stable_baselines3.common.utils import set_random_seed

from hma.local_cycle.driver import DECISIONS
from hma.local_cycle.environment import PHYSICS_DEVICES, Cycle, digest, write
from hma.local_cycle.gate import identity, read, verify_controls

MAX_SECONDS = 1800
PPO_SETTINGS = dict(
    n_steps=DECISIONS, batch_size=32, n_epochs=4, gamma=1.0, gae_lambda=0.95,
    learning_rate=0.0003, clip_range=0.2, ent_coef=0.0, vf_coef=0.5,
    policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128]), log_std_init=-1.5),
)
MATCHED = [
    dict(id="normal-42", site=42, seed=24051, practice="normal"),
    dict(id="shallow-42", site=42, seed=24052, practice="shallow"),
    dict(id="normal-7", site=7, seed=24053, practice="normal"),
    dict(id="shallow-19", site=19, seed=24054, practice="shallow"),
]


def policy(env, seed=17):
    return PPO("MlpPolicy", env, device="cpu", seed=seed, **PPO_SETTINGS)


def schedule(block, seed):
    rng = np.random.default_rng([seed, block])
    site = (7, 19, 19, 7)[block % 4]
    return dict(
        id=f"practice-{block}", site=site, seed=int(rng.integers(1_000_000, 2**31)),
        practice=("shallow", "normal")[block % 2],
    )


def episode(model, env, case, path, *, learn):
    env.stop("external_reset")
    env.path = path
    env.cases = iter([case])
    obs, _ = env.reset()
    model.policy.set_training_mode(False)
    rows = []
    for i in range(DECISIONS):
        with torch.no_grad():
            action, value, logp = model.policy(torch.as_tensor(obs[None]), deterministic=not learn)
        raw = action.cpu().numpy()
        new, reward, done, truncated, info = env.step(raw[0].clip(-1, 1))
        if truncated or not np.isfinite(reward):
            raise RuntimeError("Invalid transition")
        rows.append((obs, raw, np.array([reward]), np.array([i == 0]), value, logp))
        obs = new
        if done:
            return rows, info["reason"]
    raise RuntimeError("Missing terminal observation")


def update(model, rows):
    buffer = RolloutBuffer(
        len(rows), model.observation_space, model.action_space, device="cpu",
        gamma=model.gamma, gae_lambda=model.gae_lambda,
    )
    for row in rows:
        buffer.add(*row)
    buffer.compute_returns_and_advantage(torch.zeros(1), np.array([True]))
    model.rollout_buffer = buffer
    model.num_timesteps += len(rows)
    model.set_logger(Logger(None, []))
    model.train()
    losses = {k: float(v) for k, v in model.logger.name_to_value.items()}
    if not np.isfinite(list(losses.values())).all():
        raise ValueError("Nonfinite update")
    return losses


def checkpoint(model, path, block):
    file = path / f"block-{block}.zip"
    model.save(file)
    return dict(file=file.name, sha256=digest(file), block=block, decisions=model.num_timesteps)


def train(path, controls, seconds, blocks, seed=17, resume=None, *, physics_device="cpu"):
    if not 1 <= seconds <= MAX_SECONDS or blocks < 1:
        raise ValueError("Expected a bounded pilot")
    start = monotonic()
    torch.set_num_threads(1)
    gate = read(controls / "controls.json")
    if gate != verify_controls(controls, physics_device=physics_device):
        raise ValueError("Changed development controls")
    config = dict(identity=identity(physics_device), controls=digest(controls / "controls.json"),
                  seed=seed, ppo=PPO_SETTINGS, matched=MATCHED, learner="cpu")
    parent, block, used = None, 0, 0
    if resume:
        old = read(resume.parent / "run.json")
        parent = old["checkpoints"][-1]
        if (old["config"] != config or old["status"] not in ("complete", "stopped")
                or resume.name != parent["file"] or digest(resume) != parent["sha256"]):
            raise ValueError("Incompatible checkpoint")
        block, used = old["next"], old["charged_s"]
        parent = dict(parent, run=os.path.relpath(resume.parent, path),
                      report=digest(resume.parent / "run.json"))
    if seconds + used > MAX_SECONDS:
        raise ValueError("Campaign wall budget")
    path.mkdir(parents=True)
    record = dict(config=config, parent=parent, blocks=blocks, seconds=seconds,
                  status="running", next=block, checkpoints=[], attempts=[])

    def publish():
        wall = monotonic() - start
        spent = seconds if record["status"] == "running" else min(seconds, wall)
        record.update(wall_s=wall, charged_s=used + spent)
        tmp = path / "run.tmp"
        tmp.write_text(json.dumps(record, indent=2, allow_nan=False))
        tmp.replace(path / "run.json")

    publish()
    env = None
    try:
        env = Cycle(deadline=start + seconds, physics_device=physics_device)
        model = PPO.load(resume, env=env, device="cpu") if resume else policy(env, seed)
        record["checkpoints"].append(checkpoint(model, path, block))
        publish()
        for i in range(block, block + blocks):
            set_random_seed(seed + i)
            case = schedule(i, seed)
            attempt = dict(case=case, start_s=monotonic() - start)
            record["attempts"].append(attempt)
            publish()
            try:
                rows, reason = episode(model, env, case, path / case["id"], learn=True)
            except RuntimeError as error:
                attempt["stopped"] = str(error)
                record["next"] = i + 1
                raise
            env.check_time()
            attempt.update(reason=reason, decisions=len(rows), reward=env.total,
                           first_supported=env.first, trial_s=env.trial_s, map_s=env.map_s,
                           receipt=digest(env.path / "result.json"))
            update_start = monotonic()
            attempt["losses"] = update(model, rows)
            attempt["update_s"] = monotonic() - update_start
            env.check_time()
            record["checkpoints"].append(checkpoint(model, path, i + 1))
            record["next"] = i + 1
            publish()
            print(json.dumps(attempt, allow_nan=False), flush=True)
        record["status"] = "complete"
    except BaseException as error:
        record.update(status="stopped", reason=f"{type(error).__name__} {error}")
        if env is not None:
            env.stop(record["reason"])
        raise
    finally:
        if env is not None:
            env.close()
        publish()


def origin(run, report):
    """The folder and report where a run was first started, before any resume."""
    while (parent := report["parent"]) is not None:
        run = run / parent.get("run", "missing")
        file = run / "run.json"
        if not file.is_file() or digest(file) != parent["report"]:
            raise ValueError("Missing or changed parent run")
        old, last = read(file), {k: v for k, v in parent.items() if k not in ("run", "report")}
        if old["config"] != report["config"] or old["checkpoints"][-1] != last:
            raise ValueError("Settings changed when the run was resumed")
        report = old
    return run, report


def compare(path, run, index, seconds, *, physics_device="cpu"):
    start = monotonic()
    torch.set_num_threads(1)
    report = read(run / "run.json")
    if (report["status"] != "complete" or report["config"]["identity"] != identity(physics_device)
            or not 0 <= index < len(MATCHED)):
        raise ValueError("Expected a completed run and a fixed development case")
    first, started = origin(run, report)
    path.mkdir(parents=True)
    case = MATCHED[index]
    env = Cycle(deadline=start + seconds, physics_device=physics_device)
    try:
        for label, folder, item in (("initial", first, started["checkpoints"][0]),
                                    ("candidate", run, report["checkpoints"][-1])):
            checkpoint_path = folder / item["file"]
            if digest(checkpoint_path) != item["sha256"]:
                raise ValueError("Damaged checkpoint")
            model = PPO.load(checkpoint_path, env=env, device="cpu")
            rows, reason = episode(model, env, case, path / label, learn=False)
            write(path / f"{label}.json", dict(
                case=case, checkpoint=item, decisions=len(rows), reason=reason,
                receipt=digest(env.path / "result.json"),
                nearest_entry_m=min((row["distance_m"] for row in env.moves
                                     if row["distance_m"] is not None), default=None),
                first_supported=env.first, wall_s=monotonic() - start,
            ))
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    fit = modes.add_parser("train")
    fit.add_argument("controls", type=Path)
    fit.add_argument("--blocks", required=True, type=int)
    fit.add_argument("--resume", type=Path)
    fit.set_defaults(fn=train)
    pair = modes.add_parser("compare")
    pair.add_argument("run", type=Path)
    pair.add_argument("--index", type=int, required=True)
    pair.set_defaults(fn=compare)
    for mode in (fit, pair):
        mode.add_argument("--physics-device", choices=PHYSICS_DEVICES, default="cpu")
        mode.add_argument("path", type=Path)
        mode.add_argument("--seconds", required=True, type=int)
    args = vars(parser.parse_args())
    args.pop("fn")(**args)


if __name__ == "__main__":
    main()
