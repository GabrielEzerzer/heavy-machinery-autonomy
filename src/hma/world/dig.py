"""Two scripted passes through a shared soil bed. Targets are angles, never imposed tool poses.
Snapshots at 32 Hz include changed columns and the last substep of hydraulic and contact data.
"""

import json
from pathlib import Path
from zipfile import BadZipFile

import mujoco as mj
import numpy as np

from hma.machine.kinematics import BOOM_PIVOT, inverse_kinematics
from hma.world import hydraulic
from hma.world.articulation import articulated_model, sync
from hma.world.clearance import Clearance
from hma.world.cycle import _signature
from hma.world.excavator import POSES
from hma.world.material import SOILS
from hma.world.recording import SAMPLES, Trace, provenance
from hma.world.surface import CELL_SIZES, update_surface

FPS = 32
_SIDE = 4


def _target(swing, reach, height, pitch):
    q = inverse_kinematics(np.array([reach, BOOM_PIVOT[1], height]), np.radians(pitch))
    q[0] = np.radians(swing)
    return q


def schedule(*, legacy=False):
    """Sample each joint ramp at the controller rate, with a deeper second pass."""
    rows, stages = [], []
    start = np.r_[np.radians(POSES["Ready"]), 0, 0]

    def move(name, duration, q, speed=0.0):
        nonlocal start
        end = np.r_[q, speed, speed]
        frames = round(duration * FPS)
        rows.append(np.linspace(start, end, frames + 1)[1:])
        stages.extend([name] * frames)
        start = end

    ready = start[:4]
    move("Settle", 1, ready)
    reach = _target(-10, 6, 0.4, 126) if legacy else _target(-10, 6.6, 0.42, 105)
    carry = _target(-10, 3.4, 1.7, 167)
    aside = _target(65, 3.4, 1.7, 167)
    dump = _target(65, 5, 1.6, 90)
    depths = (0.16, 0.30) if legacy else (0.1, 0.24)
    for i, depth in enumerate(depths, 1):
        move(f"Reach {i}", 3.5, reach)
        if legacy:
            move(f"Enter {i}", 1.5, _target(-10, 6, -depth, 126))
            move(f"Cut {i}", 1.75, _target(-10, 5, -depth, 130))
            move(f"Cut {i}", 1.5, _target(-10, 4, -depth, 140))
        else:
            move(f"Enter {i}", 2.25, _target(-10, 5.55, -depth, 124))
            move(f"Cut {i}", 1.25, _target(-10, 4.85, -depth, 124))
            move(f"Cut {i}", 1.5, _target(-10, 4, -depth, 124))
        move(f"Curl {i}", 1.25, _target(-10, 3.3, 0.15, 155))
        move(f"Lift {i}", 2, carry)
        move(f"Swing {i}", 4.5, aside)
        move(f"Tip {i}", 2.5, dump)
        move(f"Dump {i}", 1, dump)
        move(f"Retract {i}", 2.5, aside)
        move(f"Return {i}", 4.5, carry)
    move("Stow", 4, _target(65 if legacy else 85, 2.4, 2.4, 167))
    travel = start[:4]
    move("Drive", 1, travel, 0.75)
    move("Cross cut" if legacy else "Along cut", 9.5, travel, 0.75)
    move("Brake", 1, travel)
    move("Hold", 1.5 if legacy else 2, travel)
    return np.vstack(rows), stages


def _starts_ok(starts, count):
    return (
        starts.shape == (count + 1,)
        and starts.dtype == np.int64
        and starts[0] == starts[1] == 0
        and (starts[1:] >= starts[:-1]).all()
    )


def _cells_ok(starts, cells, count, dx):
    return (
        _starts_ok(starts, count)
        and cells.ndim == 1
        and cells.dtype == np.int32
        and cells.size == starts[-1]
        and ((cells >= 0) & (cells < round(20 / dx) ** 2)).all()
    )


class Dig:
    scene = "dig"
    frame_dt = 1 / FPS

    def __init__(self, *, device="cuda:0", dx=0.025, hz=256, material=None, replay=None, lane=0):
        self.commands, self._stages = schedule()
        self.device = device if replay is None else "Replay"
        self.job = None
        self.summary = {}
        self._slots = self._parts = self.ground = None
        self._cut_offsets = self._cut_cells = self._cut_kg = None
        self._frames = self._mean_velocity = self._velocity_sum = None
        self.batch = None
        self.material = "sand" if material is None else material
        if replay is not None:
            if material is not None:
                raise ValueError("Replay takes the soil material from the recording")
            self._read(replay, lane)
            dx, hz = self._dx, self.hz
        if not isinstance(self.material, str) or self.material not in SOILS:
            raise ValueError("Unknown soil material")
        self.soil = SOILS[self.material]
        if dx not in CELL_SIZES or type(hz) is not int or hz not in (256, 512, 1024):
            raise ValueError("Expected 100, 50 or 25 mm cells and a rate of 256, 512 or 1024 Hz")
        self._dx, self.hz = dx, hz
        self.model = model = articulated_model(tracks=True, soil_dx=dx)
        model.opt.timestep = 1 / hz
        self.data = mj.MjData(model)
        self._signature = _signature(model)
        if replay is None:
            try:
                from hma.world.monitor import Monitor
                from hma.world.terrain import Terrain

                self.terrain = Terrain(model, 1, dx, device, self.soil)
                self._clearance = Clearance(model)
                if device != "cpu":
                    from hma.world.batch import Batch

                    self.batch = Batch(model, 1, device=device, terrain=self.terrain)
                    self.monitor = self.batch.monitor
                else:
                    self.monitor = Monitor(self.terrain)
            except ModuleNotFoundError as e:
                if e.name not in ("warp", "mujoco_warp"):
                    raise
                raise RuntimeError(
                    'Install the simulation extra with pip install -e ".[gpu]"'
                ) from e
        else:
            self._validate()
            if self._cut_offsets is not None:
                self._validate_cuts()
        self.reset()

    @property
    def finished(self):
        return self.index == len(self.commands)

    @property
    def stage(self):
        return self._stages[max(self.index - 1, 0)]

    @property
    def shaft(self):
        return self.oil["shaft"]

    @property
    def tool_force(self):
        return np.linalg.norm(self.wrench[3:])

    def reset(self):
        self.index = 0
        mj.mj_resetDataKeyframe(self.model, self.data, 0)
        sync(self.model, self.data)
        self.inventory = np.zeros(4)
        self.particles = np.empty((0, 4))
        self.loads = np.zeros(2)
        self.wrench = np.zeros(6)
        self.height = np.zeros((round(20 / self._dx),) * 2, dtype=np.float32)
        self.compaction = np.zeros_like(self.height)
        if self._frames is not None:
            if self.job is not None:
                self.height[:] = self.job.bed(self._dx)
            if self._parts is not None:
                self.ground = self.height.repeat(_SIDE, axis=0).repeat(_SIDE, axis=1)
            self._restore(0)
        else:
            if self.batch is not None:
                self.batch.reset()
            else:
                self.terrain.reset()
                if self._velocity_sum is not None:
                    self._velocity_sum[:] = 0
                self.circuit = hydraulic.Circuit(self.model, self.data)
                self.monitor.reset(
                    self.data, self.circuit.sample, self.circuit.lag, self.circuit.power
                )
            self._sample()
        update_surface(self.model, self.height)

    def _sample(self):
        if self.batch is not None:
            q, v, ctrl, oil = self.batch.snapshot()
            self.data.qpos[:], self.data.qvel[:], self.data.ctrl[:] = q[0], v[0], ctrl[0]
            self.data.time = self.index / FPS
            self.oil = oil[0]
        else:
            self.oil = self.circuit.sample.copy()
        terrain = self.terrain
        self.height[:] = terrain.height.numpy()[0]
        self.compaction[:] = terrain.compaction.numpy()[0]
        self.inventory[:] = terrain.tool.inventory.numpy()[0]
        ((packets, _),) = self._air = terrain.tool.packets()
        self.particles = packets[packets[:, 3] > 0]
        if not np.isclose(self.airborne, terrain.tool.airborne.numpy()[0], atol=1e-6, rtol=0):
            raise RuntimeError("Airborne soil inventory mismatch")
        if self.index:
            self.loads[:] = terrain.tracks.loads.numpy()[0]
            self.wrench[:] = terrain.wrench.numpy()[0, 1]
        d, oil = self.data, self.oil.reshape(1).view(np.float64)
        states = (d.qpos, d.qvel, d.ctrl, self.inventory, packets, self.loads, self.wrench, oil)
        if d.time != self.index / FPS or not all(
            np.isfinite(a).all() for a in (*states, self.height, self.compaction)
        ):
            raise RuntimeError("Invalid excavation dynamics")

    @property
    def airborne(self):
        return self.particles[:, 3].sum()

    def earthwork(self):
        """Measure the current bed against initial grade and the two-pass receiving zone."""
        area = self._dx**2
        mass = np.add(self.height, self.compaction, dtype=float) * (area * self.soil.density)
        if self.job is not None:
            mass -= self.job.bed(self._dx) * (area * self.soil.density)
        destination = round(12 / self._dx)
        cut, held, spill, released = self.inventory
        removed = -np.minimum(mass, 0).sum()
        fill = np.maximum(mass, 0).sum()
        return {
            "cut_kg": float(cut),
            "carried_kg": float(held),
            "spilled_kg": float(spill),
            "released_kg": float(released),
            "airborne_kg": float(self.airborne),
            "net_loss_in_cut_cells_kg": float(removed),
            "net_gain_in_fill_cells_kg": float(fill),
            "delivered_kg": float(mass[:, destination:].sum()),
            "other_fill_kg": float(np.maximum(mass[:, :destination], 0).sum()),
            "compaction_m3": float(self.compaction.sum(dtype=float) * area),
            "mass_error_kg": float(fill - removed + held + self.airborne),
        }

    def _cpu(self, commands):
        m, d = self.model, self.data
        for row in commands:
            mj.mj_step1(m, d)
            self._clearance.check(d)
            self.terrain.apply_cpu(m, d)
            self.circuit.apply(d, self.circuit.request(m, d, row[:4], *row[4:]))
            self.monitor.begin()
            mj.mj_step2(m, d)
            if self._velocity_sum is not None:
                self._velocity_sum += d.qvel
            self.circuit.settle(d)
            if not (
                np.isfinite(d.qpos).all()
                and np.isfinite(d.qvel).all()
                and np.isfinite(d.ctrl).all()
            ):
                raise RuntimeError("Invalid excavation dynamics")
            self.monitor.observe()

    def step(self, count=1):
        if type(count) is not int or count < 1:
            raise ValueError("Expected a positive number of frames")
        if not self.finished:
            self._advance(count)
            self._show()

    def _show(self):
        if self.batch is not None:
            sync(self.model, self.data)
        update_surface(self.model, self.height)

    def _advance(self, count):
        before = self.index
        self.index = min(before + count, len(self.commands))
        if self._frames is not None:
            self._restore(before)
        else:
            commands = self.commands[before : self.index].repeat(self.hz // FPS, axis=0)
            if self.batch is None:
                self._cpu(commands)
            else:
                self.batch.run(commands[:, None, :])
            self._sample()
        if self.batch is None:
            sync(self.model, self.data)
        if self._frames is None and self.batch is None:
            self._clearance.check(self.data)
            self.terrain.check_end(self.data)

    def record_steps(self, enabled):
        """Keep what every physics step cuts and the sum of the solver's velocities."""
        if self.batch is not None:
            self.batch.record_steps(enabled)
            return
        self.terrain.tool.record_cuts(enabled)
        self._velocity_sum = np.zeros((1, self.model.nv)) if enabled else None

    def take_velocity(self, steps):
        """Average the velocities of the physics steps since the last call or reset."""
        if self.batch is not None:
            return self.batch.take_velocity(steps)
        mean = self._velocity_sum / steps
        self._velocity_sum[:] = 0
        return mean

    def record(self, path):
        if self._frames is not None or Path(path).exists():
            raise ValueError("Record a new run to an unused path")
        self.reset()
        trace, velocities = Trace(self.height), []
        d = self.data
        t = self.terrain.tool
        self.record_steps(True)
        try:
            while True:
                trace.append(
                    d.qpos,
                    d.qvel,
                    d.ctrl,
                    self.oil,
                    self.inventory,
                    self.loads,
                    self.wrench,
                    self.height,
                    self.compaction,
                    *self._air[0],
                    *t.take_cuts(),
                    None if (parts := self.terrain.contact_cells()) is None else parts[0],
                )
                velocities.extend(self.take_velocity(self.hz // FPS))
                if self.finished:
                    break
                self._advance(1)
            self._show()
        finally:
            self.record_steps(False)
        summary = {k: v[0].item() for k, v in self.monitor.read().items()}
        runner, steel = self.terrain.screen.peak.numpy()[0]
        summary.update(runner_nearest_m=float(runner), steel_depth_m=float(steel))
        with open(path, "xb") as f:
            np.savez_compressed(
                f,
                material=self.material,
                dx=self._dx,
                hz=self.hz,
                model_sha256=self._signature,
                commands=self.commands,
                mean_velocity=velocities,
                **trace.arrays(summary),
                **provenance(self.device),
            )

    def _read(self, path, lane):
        try:
            archive = np.load(path, allow_pickle=False)
            if not isinstance(archive, np.lib.npyio.NpzFile):
                raise ValueError("Expected an NPZ excavation recording")
            with archive as a:
                prefix = ""
                if "config" in a:
                    from hma.world.trials import _read_inputs

                    trial = _read_inputs(path)
                    self.recorded_rule = trial.recorded_rule
                    self.original_attempt = trial.original_attempt
                    config, jobs, actions, claims = trial.inputs
                    prefix = f"w{lane}_"
                    if not 0 <= lane < len(jobs) or prefix + "frames" not in a:
                        raise ValueError("Missing state trace for this lane")
                    self.job = jobs[lane]
                    self.claim = bool(claims[lane])
                    self._dx, self.hz = config["dx"], config["hz"]
                    self.material = self.job.material
                    self._identity = config["expected_model"]
                    self.commands = actions[:, lane]
                    self._stages = ["Trial"] * max(1, len(actions))
                    self.signals = a["signals"][:, lane]
                    self.ideal, self.horizon = config["ideal"], config["horizon"]
                else:
                    if lane:
                        raise ValueError("Reference dig has one lane")
                    self._dx, self.hz = a["dx"].item(), a["hz"].item()
                    self.material = a["material"].item() if "material" in a else "sand"
                    self._identity = a["model_sha256"].item()
                    if "particles" not in a:
                        self.commands, self._stages = schedule(legacy=True)
                    if not np.array_equal(a["commands"], self.commands):
                        raise ValueError("Recording uses different targets")
                if prefix + "particles" not in a and self.job is None:
                    self._packet_offsets = np.zeros(len(self.commands) + 2, np.int64)
                    self._packets = np.empty((0, 4))
                else:
                    self._packets = a[prefix + "particles"]
                    self._packet_offsets = a[prefix + "packet_offsets"]
                if self.job is not None or prefix + "slots" in a or "source_sha256" in a:
                    self._slots = a[prefix + "slots"]
                    self._velocity = a[prefix + "packet_velocity"]
                    summary = a[prefix + "summary"]
                    if summary.shape != () or summary.dtype.kind not in "SU":
                        raise ValueError("Invalid recorded summary")
                    self.summary = json.loads(summary.item())
                self._frames, self._oil = a[prefix + "frames"], a[prefix + "oil"]
                if "mean_velocity" in a:
                    mean = a["mean_velocity"]
                    self._mean_velocity = mean if self.job is None else mean[:, lane]
                self._offsets, self._cells, self._values = (
                    a[prefix + k] for k in ("offsets", "cells", "values")
                )
                if prefix + "parts" in a:
                    self._parts = a[prefix + "parts"]
                self._lip_samples = 16
                if prefix + "lip_samples" in a:
                    count = a[prefix + "lip_samples"]
                    if (
                        self._parts is None
                        or a.files.count(prefix + "lip_samples") != 1
                        or count.shape != ()
                        or count.dtype.kind not in "iu"
                        or count.item() != 64
                    ):
                        raise ValueError("Invalid lip sample count")
                    self._lip_samples = count.item()
                keys = [prefix + k for k in ("cut_offsets", "cut_cells", "cut_kg")]
                if any(k in a for k in keys):
                    if any(a.files.count(k) != 1 for k in keys):
                        raise ValueError("Incomplete or duplicate cut evidence")
                    self._cut_offsets, self._cut_cells, self._cut_kg = (a[k] for k in keys)
        except (AttributeError, BadZipFile, EOFError, KeyError) as e:
            raise ValueError("Incomplete excavation recording") from e

    def _validate(self):
        count = len(self.commands) + 1
        f, offsets, cells, values = self._frames, self._offsets, self._cells, self._values
        packets, starts = self._packets, self._packet_offsets
        if (
            self._identity != self._signature
            or not all(
                isinstance(a, np.ndarray) for a in (f, offsets, cells, values, packets, starts)
            )
            or not _starts_ok(starts, count)
            or np.any(np.diff(starts) > 30 * self.hz)
            or packets.shape != (starts[-1], 4)
            or packets.dtype != np.float64
            or not np.isfinite(packets).all()
            or np.any(packets[:, 3] <= 0)
            or np.any(np.abs(packets[:, :2]) > 10)
            or f.shape != (count, self.model.nq + self.model.nv + self.model.nu + 12)
            or f.dtype != np.float64
            or not np.isfinite(f).all()
            or not np.allclose(np.linalg.norm(f[:, 3:7], axis=1), 1, atol=1e-5)
            or (f[:, -12:-8] < -1e-6).any()
            or (f[:, -8:-6] < 0).any()
            or (f[:, -11] > self.soil.capacity + 1e-6).any()
            or np.any(np.diff(f[:, [-12, -10, -9]], axis=0) < -1e-6)
            or not np.allclose(f[:, -12], f[:, -11:-8].sum(axis=1), atol=1e-5)
            or not _cells_ok(offsets, cells, count, self._dx)
            or values.shape != (cells.size, 2)
            or values.dtype != np.float32
            or not np.isfinite(values).all()
            or np.any(values[:, 0] < -2)
            or np.any((values[:, 1] < 0) | (values[:, 1] > 0.201))
        ):
            raise ValueError("Invalid excavation recording")
        parts = self._parts
        if parts is not None and (
            parts.shape != (cells.size, SAMPLES)
            or parts.dtype != np.float32
            or not np.isfinite(parts).all()
            or np.any(parts < -2 - 1e-5)
            or np.any(np.abs(parts.mean(axis=1, dtype=float) - values[:, 0]) > 1e-5)
        ):
            raise ValueError("Invalid heights within soil columns")
        mean = self._mean_velocity
        if mean is not None and (
            mean.shape != (count, self.model.nv)
            or mean.dtype != np.float64
            or not np.isfinite(mean).all()
        ):
            raise ValueError("Invalid mean velocities")
        hydraulic.validate(self._oil, np.zeros((6, 2), bool), hydraulic.RATED, count)
        columns = np.zeros(round(20 / self._dx) ** 2)
        if self.job is not None:
            columns[:] = self.job.bed(self._dx).ravel()
        if self._slots is not None and (
            self._slots.shape != (len(packets),)
            or self._slots.dtype != np.int32
            or np.any((self._slots < 0) | (self._slots >= 30 * self.hz))
            or self._velocity.shape != (len(packets), 3)
            or not np.isfinite(self._velocity).all()
        ):
            raise ValueError("Invalid flight metadata")
        ground = 0.0
        for i in range(count):
            change = slice(offsets[i], offsets[i + 1])
            ids = cells[change]
            if np.any(np.diff(ids) <= 0):
                raise ValueError("Invalid soil column order")
            updated = values[change].sum(axis=1, dtype=float)
            ground += (updated - columns[ids]).sum() * (self.soil.density * self._dx**2)
            columns[ids] = updated
            air = packets[starts[i] : starts[i + 1], 3].sum()
            cut, held, spill, dumped = f[i, -12:-8]
            if air > spill + dumped + 1e-6 or abs(ground + held + air) > max(0.1, 0.001 * cut):
                raise ValueError("Recorded terrain disagrees with soil inventory")

    def _validate_cuts(self):
        offsets, cells, kg = self._cut_offsets, self._cut_cells, self._cut_kg
        if (
            not all(isinstance(a, np.ndarray) for a in (offsets, cells, kg))
            or not _cells_ok(offsets, cells, len(self._frames), self._dx)
            or kg.shape != cells.shape
            or kg.dtype != np.float64
            or not np.isfinite(kg).all()
            or np.any(kg <= 0)
        ):
            raise ValueError("Invalid cut evidence")
        expected = np.diff(self._frames[:, -12], prepend=0.0)
        for i, amount in enumerate(expected):
            change = slice(offsets[i], offsets[i + 1])
            if np.any(np.diff(cells[change]) <= 0):
                raise ValueError("Invalid cut column order")
            if abs(kg[change].sum() - amount) > 1e-8:
                raise ValueError("Recorded cut disagrees with soil inventory")

    def _restore(self, before):
        f = self._frames[self.index]
        m, d = self.model, self.data
        d.time = self.index / FPS
        d.qpos[:] = f[: m.nq]
        d.qvel[:] = f[m.nq : m.nq + m.nv]
        d.ctrl[:] = f[-12 - m.nu : -12]
        self.inventory[:] = f[-12:-8]
        a, b = self._packet_offsets[self.index : self.index + 2]
        self.particles = self._packets[a:b]
        self.loads[:] = f[-8:-6]
        self.wrench[:] = f[-6:]
        self.oil = self._oil[self.index]
        for i in range(before + 1, self.index + 1):
            change = slice(self._offsets[i], self._offsets[i + 1])
            indices = self._cells[change]
            self.height.ravel()[indices] = self._values[change, 0]
            self.compaction.ravel()[indices] = self._values[change, 1]
            if self._parts is not None:
                n = len(self.height)
                row, col = np.divmod(indices, n)
                within = self._parts[change].reshape(-1, _SIDE, _SIDE)
                self.ground.reshape(n, _SIDE, n, _SIDE)[row, :, col] = within
