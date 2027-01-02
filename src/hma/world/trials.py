"""Synchronous 32 Hz excavation trials. Only reset and step return controller inputs."""

import hashlib
import json
import re
from pathlib import Path
from typing import NamedTuple
from zipfile import BadZipFile

import mujoco as mj
import numpy as np

from hma.machine.kinematics import JOINT_LIMITS, LIMIT_TOLERANCE
from hma.world import scoring
from hma.world.articulation import articulated_model, sync
from hma.world.cycle import _signature
from hma.world.dig import FPS, Dig
from hma.world.drive import SPEED
from hma.world.faults import MachineFault
from hma.world.material import SOILS
from hma.world.monitor import Audit, support
from hma.world.recording import Trace, provenance, read_provenance
from hma.world.scenario import Scenario
from hma.world.scoring import score
from hma.world.sensors import Sensors, observe, vector
from hma.world.surface import CELL_SIZES

_LO, _HI = np.array(list(JOINT_LIMITS.values())).T
_MIN = np.r_[-np.pi, _LO, -SPEED, -SPEED]
_MAX = np.r_[np.pi, _HI, SPEED, SPEED]
_LOWER = np.minimum(_MIN - LIMIT_TOLERANCE, _MIN.astype(np.float32))
_UPPER = np.maximum(_MAX + LIMIT_TOLERANCE, _MAX.astype(np.float32))


def _identity(jobs, dx):
    digest = hashlib.sha256()
    for job in jobs:
        digest.update(json.dumps(job.parameters(), sort_keys=True).encode())
        digest.update(json.dumps(vars(SOILS[job.material]), sort_keys=True).encode())
        for array in (job.bed(dx), job.target(dx), *job.masks(dx)):
            digest.update(array.tobytes())
    return digest.hexdigest()


def _binding(config, actions, claims):
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    digest.update(actions.tobytes())
    digest.update(claims.tobytes())
    return digest.hexdigest()


def _has_trace(data, count, steps, declared):
    channels = {key for key in data.files if re.match(r"w\d+_", key)}
    if declared is not True and not channels and "signals" not in data:
        return False
    if declared is False:
        raise ValueError("Unexpected state evidence in command archive")
    fields = {
        "frames",
        "oil",
        "cells",
        "values",
        "offsets",
        "particles",
        "packet_offsets",
        "slots",
        "packet_velocity",
        "summary",
    }
    if declared or any("_cut_" in key for key in channels):
        fields.update(("cut_offsets", "cut_cells", "cut_kg"))
    if any(key.endswith("_parts") for key in channels):
        fields.add("parts")
        if any(key.endswith("_lip_samples") for key in channels):
            fields.add("lip_samples")
    expected = {f"w{i}_{field}" for i in range(count) for field in fields}
    missing = (expected | {"signals"}).difference(data.files)
    if missing:
        raise ValueError(f"Missing state evidence: {', '.join(sorted(missing))}")
    if channels - expected:
        raise ValueError("Unexpected trial state channels")
    if data["signals"].shape != (steps + 1, count, 31):
        raise ValueError("Invalid trial signals")
    if "mean_velocity" in data and data["mean_velocity"].shape[:2] != (steps + 1, count):
        raise ValueError("Invalid mean velocities")
    return True


def _read_attempt(config, schema, has_trace):
    if schema < 3:
        return dict(scope="batch", status="unknown", reason=None)
    attempt = config.pop("original_attempt")
    if (
        not isinstance(attempt, dict)
        or attempt.keys() != {"scope", "status", "reason"}
        or attempt["scope"] != "batch"
        or attempt["status"] not in ("scored", "stopped", "failed")
        or (has_trace and attempt["status"] != "scored")
        or (attempt["status"] == "scored" and attempt["reason"] is not None)
        or (attempt["status"] == "failed" and not attempt["reason"])
        or (attempt["reason"] is not None and not isinstance(attempt["reason"], str))
    ):
        raise ValueError("Invalid original trial attempt")
    return attempt


class _Archive(NamedTuple):
    inputs: tuple
    trace_device: str | None
    recorded_rule: dict | None
    original_attempt: dict


def _read_inputs(path):
    try:
        with np.load(path, allow_pickle=False) as data:
            if len(set(data.files)) != len(data.files):
                raise ValueError("Duplicate trial archive entries")
            config = json.loads(data["config"].item())
            recorded_rule = None
            schema = config["schema"]
            if type(schema) is not int or schema not in (1, 2, 3):
                raise ValueError("Unknown input format")
            declared = None
            if schema >= 2:
                signature = config.pop("input_sha256")
                if signature != _binding(config, data["actions"], data["claims"]):
                    raise ValueError("Invalid trial inputs or changed site")
            if schema == 3:
                declared = config.pop("trace")
                if type(declared) is not bool:
                    raise ValueError("Invalid trial trace flag")
                recorded_rule = config.pop("scoring")
                scoring.validate_rule(recorded_rule)
            del config["schema"]
            jobs = [Scenario(**params) for params in config.pop("jobs")]
            digest = config.pop("site_sha256")
            depth = config.pop("depth", False)
            colour = config.pop("colour", True)
            actions, claims = data["actions"], data["claims"]
            has_trace = _has_trace(data, len(jobs), len(actions), declared)
            attempt = _read_attempt(config, schema, has_trace)
            device, *_ = read_provenance(data, required=schema >= 2 or has_trace)
            if "soil" in data:
                soil = json.loads(data["soil"].item())
                if (
                    not jobs
                    or soil != vars(SOILS[jobs[0].material])
                    or any(isinstance(value, bool) for value in soil.values())
                ):
                    raise ValueError("Invalid recorded soil or changed site")
            elif schema >= 2 or has_trace:
                raise ValueError("Missing recorded soil")
            if schema >= 2 or has_trace or "issued" in data:
                raw = data["issued"]
                if (
                    raw.shape != actions.shape
                    or raw.dtype != np.float64
                    or (raw < _LOWER).any()
                    or (raw > _UPPER).any()
                    or not np.array_equal(np.clip(raw, _MIN, _MAX), actions)
                ):
                    raise ValueError("Issued and accepted commands differ")
    except (AttributeError, BadZipFile, EOFError, KeyError, TypeError) as error:
        raise ValueError("Invalid trial input archive") from error
    if (
        not jobs
        or any(j.material != jobs[0].material for j in jobs)
        or config.keys() != {"dx", "hz", "horizon", "camera", "ideal", "expected_model"}
        or type(config["horizon"]) is not int
        or type(config["camera"]) is not bool
        or type(config["ideal"]) is not bool
        or type(depth) is not bool
        or (depth and not config["camera"])
        or type(colour) is not bool
        or not (colour or depth)
        or not isinstance(config["expected_model"], str)
        or digest != _identity(jobs, config["dx"])
        or actions.ndim != 3
        or actions.shape[1:] != (len(jobs), 6)
        or len(actions) > config["horizon"]
        or actions.dtype != np.float64
        or not np.isfinite(actions).all()
        or (actions < _MIN).any()
        or (actions > _MAX).any()
        or claims.shape != (len(jobs),)
        or claims.dtype != bool
    ):
        raise ValueError("Invalid trial inputs or changed site")
    config.update(count=len(jobs), material=jobs[0].material)
    if depth:
        config["depth"] = True
    if not colour:
        config["colour"] = False
    return _Archive(
        (config, jobs, actions, claims), device if has_trace else None, recorded_rule, attempt
    )


def read_inputs(path):
    """Load model inputs only. Recompute the score by running the actions again."""
    return _read_inputs(path).inputs


def _check(reading):
    if (reading["peak_tilt_rad"] > np.radians(20)).any():
        raise MachineFault("Base tilt exceeded 20 degrees")
    if (reading["longest_unsupported_s"] >= 0.1).any():
        raise MachineFault("Both tracks unsupported for 100 ms")


def _check_camera(camera, depth, colour):
    if depth and not camera:
        raise ValueError("Depth requires the RGB camera")
    if not (colour or depth):
        raise ValueError("Expected colour, depth or both from the camera")


def _targets(actions, count):
    a = np.ma.asarray(actions)
    if a.dtype.kind not in "iuf" or np.ma.is_masked(a):
        raise ValueError("Expected unmasked real targets")
    a = np.array(a, dtype=float)
    if (
        a.shape != (count, 6)
        or not np.isfinite(a).all()
        or (a < _LOWER).any()
        or (a > _UPPER).any()
    ):
        raise ValueError("Expected reachable swing, boom, arm, bucket and belt targets")
    return a


class Trials:
    """One native CPU reference or a fixed-width CUDA batch with a shared soil type.

    A simulation fault rejects the entire block. Reset before continuing. All sites
    share the decision clock. The caller decides when to stop or declare completion.
    """

    def __init__(
        self,
        count=1,
        *,
        device="cpu",
        dx=0.025,
        hz=256,
        material="sand",
        ideal=False,
        camera=False,
        depth=False,
        colour=True,
        horizon=72 * FPS,
        expected_model=None,
    ):
        if type(count) is not int or count < 1 or type(horizon) is not int or horizon < 1:
            raise ValueError("Expected positive world and decision counts")
        if type(hz) is not int or hz not in (256, 512, 1024) or dx not in CELL_SIZES:
            raise ValueError("Unsupported physics rate or grid spacing")
        if material not in SOILS or (count != 1 and (camera or device == "cpu")):
            raise ValueError("Expected known soil and one world for CPU or RGB")
        _check_camera(camera, depth, colour)
        self.count, self.device, self.material = count, device, material
        self.dx, self.hz, self.horizon = dx, hz, horizon
        self.ideal, self.camera, self.depth, self.colour = ideal, camera, depth, colour
        self.scene, self.soil = "dig", SOILS[material]
        self._camera = None
        self._active = False
        self._jobs = ()
        if device == "cpu":
            self._cpu = Dig(device=device, dx=dx, hz=hz, material=material)
            self.model, self.data = self._cpu.model, self._cpu.data
            self._signature = self._cpu._signature
            self._engine = self._cpu
        else:
            from hma.world.batch import Batch
            from hma.world.terrain import Terrain

            self.model = articulated_model(tracks=True, soil_dx=dx)
            self.model.opt.timestep = 1 / hz
            self._signature = _signature(self.model)
            self.data = mj.MjData(self.model)
            terrain = Terrain(self.model, count, dx, device, SOILS[material])
            self._engine = Batch(self.model, count, device=device, terrain=terrain)
        if expected_model is not None and self._signature != expected_model:
            raise ValueError("Machine model differs from saved inputs")
        self._terrain = self._engine.terrain
        self._engine.monitor.audit = Audit(self._terrain)
        self._screen = self._terrain.screen

    @property
    def terrain(self):
        """Live soil arrays for inspection between decisions."""
        return self._terrain

    def state(self):
        """Copies of the current positions and velocities, one row per world."""
        if self.device == "cpu":
            return self.data.qpos[None].copy(), self.data.qvel[None].copy()
        return self._engine.snapshot()[:2]

    def contact_peaks(self, world=0):
        """Largest runner and steel depths in metres through the last recorded contact sample."""
        if not self._jobs:
            return (0.0, 0.0)
        return tuple(self._peaks[world].tolist())

    def close(self, *, reason=None):
        """Stop the batch, optionally recording why the caller stopped before scoring."""
        if self._active and reason is not None:
            self._attempt["reason"] = str(reason)
        self._active = False
        self._engine.record_steps(False)
        if self._camera is not None:
            self._camera.close()
            self._camera = None

    def _simulate(self, operation, *args):
        try:
            return operation(*args)
        except BaseException as error:
            self._failed(error)
            raise

    def _failed(self, error):
        if isinstance(error, KeyboardInterrupt | SystemExit):
            self._attempt["reason"] = f"Interrupted by {type(error).__name__} {error}".rstrip()
        elif isinstance(error, Exception):
            self._attempt.update(status="failed", reason=str(error) or type(error).__name__)

    def reset(self, jobs, *, record=False):
        jobs = tuple(jobs)
        if len(jobs) != self.count or any(
            not isinstance(j, Scenario) or j.material != self.material for j in jobs
        ):
            raise ValueError("Expected a matching scenario for every world")
        self._begin(jobs)
        return self._simulate(self._reset, jobs, record)

    def _begin(self, jobs):
        self.close()
        self._jobs = jobs
        self._actions, self._issued, self._signals, self._velocities = [], [], [], []
        self._results = None
        self._scoring = scoring.rule()
        self._claims = np.zeros(self.count, bool)
        self.tick = 0
        self._peaks = np.zeros((self.count, 2))
        self._peak_ticks = np.zeros((self.count, 2), dtype=int)
        self._attempt = dict(scope="batch", status="stopped", reason=None)

    def _reset(self, jobs, record):
        self._engine.reset()
        initial = np.stack([j.bed(self.dx) for j in jobs])
        self._traces = [Trace(h) for h in initial] if record else []
        if record:
            self._engine.record_steps(True)
        self._terrain.height.assign(initial)
        oil = self._cpu.circuit.sample if self.device == "cpu" else self._engine.snapshot()[3]
        self._engine.monitor.audit.reset(initial, oil["stored"])
        self._sensors = [Sensors(j.rng(10), ideal=self.ideal) for j in jobs]
        if self.camera:
            self._film(jobs[0])
        obs = self._observe()
        self._active = True
        return obs

    def _film(self, job, views=None):
        from hma.world.camera import Camera

        self._camera = Camera(
            self,
            job.rng(11),
            ideal=self.ideal,
            depth_rng=job.rng(12) if self.depth else None,
            colour=self.colour,
            views=views,
        )

    def _observe(self):
        if self.device == "cpu":
            q = self.data.qpos[None]
            v = self.data.qvel[None]
            pressure = self._cpu.circuit.sample["pressure"][None]
        else:
            q, v, pressure = (self._engine.report[k] for k in ("q", "v", "pressure"))
        packets = observe(self._sensors, [self.tick] * self.count, q, v, pressure)
        if self._camera is not None and self._camera.exposing:
            from hma.world.camera import pose

            t = self._terrain
            soil = (a.numpy()[0] for a in (t.height, t.tool.inventory, t.tool.particles))
            pose(self, q[0], v[0], *soil)
        if self._camera is not None:
            packets[0].update(self._camera.observe(self.tick))
        if self._traces:
            if self.device == "cpu":
                ctrl, oil = self.data.ctrl[None], self._cpu.circuit.sample.reshape(1)
            else:
                q, v, ctrl, oil = self._engine.snapshot()
            t = self._terrain
            raw = [
                a.numpy()
                for a in (t.tool.inventory, t.tracks.loads, t.wrench, t.height, t.compaction)
            ]
            soil, cuts, parts = t.tool.packets(), t.tool.take_cuts(), t.contact_cells()
            self._velocities.append(self._engine.take_velocity(self.hz // FPS))
            for i, trace in enumerate(self._traces):
                inv, loads, wrench, h, c = (a[i] for a in raw)
                air, cut = soil[i], cuts[i]
                within = None if parts is None else parts[i]
                state = q[i], v[i], ctrl[i], oil[i], inv, loads, wrench[1], h, c
                trace.append(*state, *air, cut, within)
            self._signals.append(np.stack([np.r_[p["timestamp"], vector(p)] for p in packets]))
        return packets

    def step(self, actions):
        if not self._active or self.tick >= self.horizon:
            raise RuntimeError("Reset before stepping")
        a = _targets(actions, self.count)
        self._active = False
        self._issued.append(a)
        self._actions.append(np.clip(a, _MIN, _MAX))
        return self._simulate(self._step)

    def _step(self):
        commands = np.repeat(self._actions[-1][None], self.hz // FPS, axis=0)
        if self.device == "cpu":
            self._cpu._cpu(commands[:, 0])
            sync(self.model, self.data)
            self._cpu._clearance.check(self.data)
            self._terrain.check_end(self.data)
            peaks, held = self._screen.peak.numpy(), self._engine.monitor.read()
        else:
            self._engine.run(commands)
            report = self._engine.report
            peaks, held = report["peak"], support(report, self._terrain.dt)
        self.tick += 1
        self._peak_ticks[peaks > self._peaks] = self.tick
        self._peaks[:] = peaks
        _check(held)
        packets = self._observe()
        self._active = True
        return packets

    def finish(self, *, claimed=None):
        """Close the rollout and score it privately. One bool per site records a finish claim."""
        if not self._active:
            raise RuntimeError("No valid rollout to score")
        if claimed is None:
            claimed = np.zeros(self.count, bool)
        claims = np.ma.asarray(claimed)
        if claims.shape != (self.count,) or claims.dtype != bool or np.ma.is_masked(claims):
            raise ValueError("Expected one boolean finish claim per world")
        self._claims = np.array(claims)
        return self._simulate(self._finish)

    def _finish(self):
        self.close()
        summary = self._engine.monitor.read()
        if (abs(summary["residual_j"]) > 0.02 * summary["shaft_j"] + 1e-6).any():
            raise RuntimeError("Hydraulic energy discrepancy exceeds 2%")
        t = self._terrain
        h, c = t.height.numpy(), t.compaction.numpy()
        inv, air = t.tool.inventory.numpy(), t.tool.airborne.numpy()
        if not np.allclose(t.tool.particles.numpy()[:, :, 3].sum(axis=1), air, rtol=0, atol=1e-6):
            raise RuntimeError("Airborne inventory mismatch")
        results = []
        self._scoring = scoring.rule()
        for i, job in enumerate(self._jobs):
            row = score(
                job.bed(self.dx),
                job.target(self.dx),
                *job.masks(self.dx),
                h[i],
                c[i],
                inv[i],
                air[i],
                dx=self.dx,
                density=SOILS[job.material].density,
            )
            row.update({name: values[i].item() for name, values in summary.items()})
            row["runner_nearest_m"], row["steel_depth_m"] = self._peaks[i].tolist()
            row["runner_tick"], row["steel_tick"] = self._peak_ticks[i].tolist()
            row["inspect_contact"] = bool(self._peaks[i].max() > scoring.MAX_CONTACT_M)
            row["complete"] = row["complete"] and not row["inspect_contact"]
            row["time_s"] = self.tick / FPS
            row["claimed"] = bool(self._claims[i])
            row["false_finish"] = bool(self._claims[i] and not row["complete"])
            row["timeout"] = (
                self.tick == self.horizon and not row["complete"] and not row["claimed"]
            )
            results.append(row)
        self._results = [row.copy() for row in results]
        self._attempt["status"] = "scored"
        return results

    def save_inputs(self, path):
        """Preserve the accepted commands, including a final step that faulted."""
        if not self._jobs:
            raise RuntimeError("Reset before saving inputs")
        config = dict(
            schema=3,
            trace=self._results is not None and bool(self._traces),
            scoring=self._scoring,
            original_attempt=self._attempt,
            expected_model=self._signature,
            jobs=[vars(j) for j in self._jobs],
            dx=self.dx,
            hz=self.hz,
            horizon=self.horizon,
            camera=self.camera,
            ideal=self.ideal,
            site_sha256=_identity(self._jobs, self.dx),
        )
        if self.depth:
            config["depth"] = True
        if not self.colour:
            config["colour"] = False
        actions = np.asarray(self._actions, dtype=float).reshape(-1, self.count, 6)
        config["input_sha256"] = _binding(config, actions, self._claims)
        evidence = {}
        if config["trace"]:
            for i, trace in enumerate(self._traces):
                for key, value in trace.arrays(self._results[i]).items():
                    evidence[f"w{i}_{key}"] = value
            evidence.update(signals=self._signals, mean_velocity=self._velocities)
        with Path(path).open("xb") as stream:
            np.savez_compressed(
                stream,
                config=json.dumps(config),
                actions=actions,
                claims=self._claims,
                issued=np.asarray(self._issued, dtype=float).reshape(actions.shape),
                **provenance(self.device),
                **evidence,
                soil=json.dumps(vars(self.soil)),
            )
