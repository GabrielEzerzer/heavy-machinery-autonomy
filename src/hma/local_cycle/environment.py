"""One camera and parked machine per Gymnasium environment."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from time import monotonic

import gymnasium as gym
import numpy as np

from hma.local_cycle.driver import (
    CALIBRATION,
    DECISIONS,
    DESTINATION_TICK,
    SIZE,
    Driver,
    calibration,
    task,
)
from hma.local_cycle.evidence import APPROACH, COVERAGE, LIMIT, LOSS, RETAINED, feedback
from hma.world.dig import FPS
from hma.world.recording import provenance
from hma.world.scenario import Scenario
from hma.world.trials import Trials

CONTROLLER_SCHEMA = "utf8-lf-v2"
SITES = (7, 19, 42)
PHYSICS_DEVICES = ("cpu", "cuda:0")


def check_device(physics_device):
    if physics_device not in PHYSICS_DEVICES:
        raise ValueError("Unsupported physics device")
    return physics_device


def matches_trace(reference, replay, physics_device):
    return (
        reference.get("device") == check_device(physics_device)
        and all(reference.get(key) and reference[key] == replay.get(key)
                for key in ("device", "revision", "versions", "source_sha256"))
    )


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def controller_digest(*, raw=False):
    code = hashlib.sha256()
    package = Path(__file__).parent
    for folder in (package, package.parent / "extraction"):
        for path in sorted(folder.glob("*.py")):
            name = path.relative_to(package.parent).as_posix()
            content = path.read_bytes() if raw else path.read_text(encoding="utf-8").encode()
            code.update(name.encode() + b"\0" + content)
    return code.hexdigest()


def write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def graphics(camera):
    try:
        from OpenGL.GL import GL_RENDERER, GL_VENDOR, GL_VERSION, glGetString
    except ImportError:
        return None
    result = {}
    for name, view in (("rgb", camera._view), ("depth", camera._range)):
        if view is None:
            continue
        with view.gl.as_current():
            result[name] = [
                glGetString(key).decode() for key in (GL_VENDOR, GL_RENDERER, GL_VERSION)
            ]
    return result


class Cycle(gym.Env):
    observation_space = gym.spaces.Box(-np.inf, np.inf, (SIZE,), np.float32)
    action_space = gym.spaces.Box(-1.0, 1.0, (4,), np.float32)

    def __init__(self, path=None, deadline=np.inf, *, physics_device="cpu", dx=0.1, hz=256):
        self._path, self.deadline = path, deadline
        self._attempt_root = Path(path) if path is not None else None
        self.cases = iter(())
        self.active = False
        self.trial_s = self.map_s = 0.0
        self.world = Trials(
            count=1, device=check_device(physics_device), dx=dx, hz=hz,
            horizon=CALIBRATION + DECISIONS,
            camera=True, depth=True, colour=False, ideal=False,
        )

    @property
    def path(self):
        return self._path

    @path.setter
    def path(self, folder):
        self.stop("external_reset")
        self._path = self._attempt_root = Path(folder)

    def check_time(self):
        if monotonic() >= self.deadline:
            raise TimeoutError("Wall budget")

    def packet(self, command=None):
        self.check_time()
        start = monotonic()
        try:
            if command is None:
                self.opened = True
                (packet,) = self.world.reset([self.job], record=True)
            else:
                self.driver.command = command
                (packet,) = self.world.step([command])
        finally:
            self.trial_s += monotonic() - start
        start = monotonic()
        try:
            if not self.depth_times or packet["depth_time_s"] != self.depth_times[-1]:
                self.depth_times.append(packet["depth_time_s"])
                self.depth.append(packet["depth_mm"])
            self.packets.append({
                k: v for k, v in packet.items() if k != "depth_mm"
            })
            self.driver.receive(packet)
        finally:
            self.map_s += monotonic() - start

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.stop("external_reset")
        case = next(self.cases)
        if case["site"] not in SITES or not isinstance(case["id"], str) or not case["id"]:
            raise ValueError("Expected a named development case")
        self.job = Scenario(case["site"], sensor_seed=case["seed"])
        spec = self.job.specification()
        patch, zone = task(spec, case["practice"])
        self.check_time()
        if self._attempt_root is None:
            raise ValueError("Missing attempt directory")
        self._path = self._attempt_root
        if (self.path / "case.json").exists():
            if Path(case["id"]).name != case["id"] or case["id"] in (".", ".."):
                raise ValueError("Expected a single attempt name")
            self._path = self._attempt_root / "attempts" / case["id"]
        self.path.mkdir(exist_ok=True, parents=True)
        self.start = monotonic()
        self.trial_s = self.map_s = self.total = self.previous = 0.0
        self.depth, self.depth_times, self.packets, self.moves = [], [], [], []
        self.driver = Driver()
        self.obs = self.first = None
        self.meta = dict(
            case=case, patch=asdict(patch), zone=asdict(zone), dx=self.world.dx, hz=self.world.hz,
            calibration_ticks=CALIBRATION, decisions=DECISIONS, fps=FPS, ideal=False,
            camera=True, depth=True, colour=False, reference=provenance(self.world.device),
            controller=controller_digest(), controller_schema=CONTROLLER_SCHEMA,
            controller_raw_sha256=controller_digest(raw=True),
            reward=dict(approach=APPROACH, retained=RETAINED, loss=LOSS, limit=LIMIT,
                        coverage=COVERAGE, gamma=1),
        )
        write(self.path / "case.json", self.meta)
        self.active = True
        self.opened = False
        try:
            self.packet()
            self.meta["renderer"] = graphics(self.world._camera)
            for command in calibration(spec["swing_deg"]):
                self.packet(command)
                if self.driver.tick == DESTINATION_TICK:
                    empty = self.driver.calibrate()
            start = monotonic()
            self.driver.begin(patch, zone, empty)
            self.obs = self.driver.observe()
            self.map_s += monotonic() - start
            return self.obs.copy(), {"id": case["id"]}
        except BaseException as error:
            self.stop(f"{type(error).__name__} {error}")
            raise

    def step(self, action):
        if not self.active:
            raise RuntimeError("No open assignment")
        try:
            command = self.driver.move(action)
            self.packet(command)
            start = monotonic()
            self.driver.update_evidence()
            self.obs = self.driver.observe()
            self.map_s += monotonic() - start
            result = self.driver.transfer.result(self.driver.blocked)
            if result["transfer_m3"] > 0 and self.first is None:
                self.first = dict(
                    tick=self.driver.tick, wall_s=monotonic() - self.start,
                    assignment_s=(self.driver.tick - CALIBRATION) / FPS,
                )
            done = self.driver.blocked is not None or len(self.moves) + 1 == DECISIONS
            value = feedback(self.previous, self.driver.progress, result["value"] if done else None)
            self.previous = self.driver.progress
            self.total += value
            self.moves.append(dict(
                tick=self.driver.tick, action=np.asarray(action).tolist(), command=command.tolist(),
                distance_m=self.driver.distance, potential=self.previous, reward=value,
            ))
            info = {"id": self.meta["case"]["id"], "reason": None}
            if done:
                if not np.isclose(self.total, result["value"], rtol=0, atol=1e-8):
                    raise RuntimeError("Invalid accumulated reward")
                info.update(reason=result["reason"], terminal_observation=self.obs.copy())
                self.world.finish()
                self.archive("terminated", result)
            return self.obs.copy(), float(value), done, False, info
        except BaseException as error:
            self.stop(f"{type(error).__name__} {error}")
            raise

    def archive(self, status, result):
        self.active = False
        if self.opened:
            self.world.save_inputs(self.path / "trial.npz")
        if self.packets:
            data = {k: np.stack([p[k] for p in self.packets]) for k in self.packets[0]}
            with (self.path / "packets.npz").open("xb") as stream:
                np.savez_compressed(stream, **data, depth_mm=np.stack(self.depth),
                                    images_s=self.depth_times)
        if self.obs is not None:
            np.save(self.path / "last.npy", self.obs, allow_pickle=False)
        write(self.path / "actions.json", self.moves)
        write(self.path / "evidence.json", getattr(self.driver, "log", []))
        hashes = {p.name: digest(p) for p in self.path.iterdir() if p.is_file()}
        write(self.path / "result.json", dict(
            **self.meta, status=status, result=result, first_supported=self.first,
            total=self.total, ticks=self.driver.tick, wall_s=monotonic() - self.start,
            assignment_s=max(0, self.driver.tick - CALIBRATION) / FPS,
            trial_s=self.trial_s, map_s=self.map_s, sha256=hashes,
        ))

    def stop(self, reason):
        if self.active:
            self.world.close(reason=reason)
            self.archive("stopped", dict(reason=reason))

    def close(self):
        self.stop("external_close")
        self.world.close()
