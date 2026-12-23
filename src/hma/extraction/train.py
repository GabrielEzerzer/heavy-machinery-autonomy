"""Bounded PPO updates. An update boundary is also an episode boundary."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.utils import set_random_seed

from hma.extraction.reach import FPS, Reach
from hma.world.recording import provenance

STEPS = 2 * FPS


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def settings(seed):
    code = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        code.update(path.read_bytes())
    return dict(
        task="reach",
        seed=seed,
        steps=STEPS,
        dx=0.1,
        hz=256,
        controller=code.hexdigest(),
        simulator=provenance("cpu"),
        packages={p: version(p) for p in ("torch", "stable_baselines3", "gymnasium")},
    )


def save(model, path):
    name = path / f"step-{model.num_timesteps}.zip"
    tmp = name.with_suffix(".tmp.zip")
    model.save(tmp)
    tmp.replace(name)
    return dict(file=name.name, sha256=digest(name), steps=model.num_timesteps)


def train(path, updates, seconds, seed=17, resume=None):
    if updates < 1 or not 1 <= seconds <= 600 or not 0 <= seed < 2**31:
        raise ValueError("Expected positive updates, 1..600 seconds and a nonnegative seed")
    torch.set_num_threads(1)
    start = monotonic()
    config = settings(seed)
    path.mkdir(parents=True)
    env = Reach(path, start + seconds)
    try:
        if resume:
            parent = json.loads((resume.parent / "run.json").read_text())
            if parent["config"] != config or not any(
                item["file"] == resume.name and item["sha256"] == digest(resume)
                for item in parent["checkpoints"]
            ):
                raise ValueError("Incompatible or damaged checkpoint")
            model = PPO.load(resume, env=env, device="cpu")
        else:
            model = PPO(
                "MlpPolicy",
                env,
                n_steps=STEPS,
                batch_size=32,
                n_epochs=4,
                gamma=1,
                learning_rate=0.001,
                device="cpu",
                seed=seed,
            )
        first = model.num_timesteps
        run = dict(
            config=config,
            updates=updates,
            seconds=seconds,
            parent=digest(resume) if resume else None,
            checkpoints=[],
            status="running",
        )

        def publish():
            run.update(wall_s=monotonic() - start, new_steps=model.num_timesteps - first)
            tmp = path / "run.tmp"
            tmp.write_text(json.dumps(run, indent=2, allow_nan=False))
            tmp.replace(path / "run.json")

        def checkpoint():
            item = save(model, path)
            run["checkpoints"].append(item)
            publish()
            print(json.dumps(dict(**item, wall_s=run["wall_s"])), flush=True)

        checkpoint()
        for _ in range(updates):
            if monotonic() >= env.deadline:
                raise TimeoutError("Wall budget")
            block = model.num_timesteps // STEPS
            rng = np.random.default_rng([seed, block])
            set_random_seed(int(rng.integers(2**31)))
            env.cases = iter(map(int, rng.integers(2**31, size=STEPS // FPS)))
            model.set_env(env)
            model.learn(STEPS, reset_num_timesteps=False)
            losses = {
                k: float(v) for k, v in model.logger.name_to_value.items() if k.startswith("train/")
            }
            if not np.isfinite(list(losses.values())).all():
                raise RuntimeError("Nonfinite PPO update")
            env.log("update", steps=model.num_timesteps, losses=losses)
            checkpoint()
        run.update(status="complete")
        publish()
    except BaseException as error:
        reason = f"{type(error).__name__} {error}"
        if "run" in locals():
            run.update(status="stopped", reason=reason)
            publish()
        env.stop(reason)
        if not isinstance(error, TimeoutError):
            raise
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--resume", type=Path)
    train(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
