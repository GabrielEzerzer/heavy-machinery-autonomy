"""CUDA-resident hydraulic cycles with independent inputs and keyframe resets."""

import mujoco_warp as mjw
import numpy as np
import warp as wp

from hma.machine.kinematics import JOINT_LIMITS, LIMIT_TOLERANCE
from hma.world import gpu_hydraulic as gpu
from hma.world import hydraulic, pumps, transmission
from hma.world.clearance import CLEARANCE_BIT, Clearance
from hma.world.monitor import Monitor, _Totals, check_balance
from hma.world.terrain import Terrain, _bounds

wp.set_module_options({"enable_backward": False})

_JOINT_LO, _JOINT_HI = np.array(list(JOINT_LIMITS.values())).T
_BLOCK_SIZES = (1, 8, 16, 32)


@wp.kernel
def _pack_end_terrain(
    overflow: wp.array[int],
    invalid: wp.array[wp.bool],
    guard: wp.array[int],
    flight_error: wp.array[int],
    q: wp.array2d[float],
    v: wp.array2d[float],
    oil: wp.array[gpu.Sample],
    peak: wp.array2d[float],
    totals: wp.array[_Totals],
    status: wp.array2d[int],
    packed: wp.array2d[wp.float64],
):
    w = wp.tid()
    s0 = overflow[w]
    s1 = 1 if invalid[w] else 0
    s2 = guard[w]
    s3 = flight_error[w]
    status[w, 0] = s0
    status[w, 1] = s1
    status[w, 2] = s2
    status[w, 3] = s3
    packed[w, 0] = wp.float64(s0)
    packed[w, 1] = wp.float64(s1)
    packed[w, 2] = wp.float64(s2)
    packed[w, 3] = wp.float64(s3)
    for j in range(21):
        packed[w, 4 + j] = wp.float64(q[w, j])
    for j in range(20):
        packed[w, 25 + j] = wp.float64(v[w, j])
    sample = oil[w]
    for j in range(12):
        packed[w, 45 + j] = sample.pressure[j]
    packed[w, 57] = wp.float64(peak[w, 0])
    packed[w, 58] = wp.float64(peak[w, 1])
    t = totals[w]
    packed[w, 59] = t.sin_half_tilt_sq
    packed[w, 60] = wp.float64(t.longest)


class Batch:
    """Advance tracked machines together. A terrain hook enqueues its kernels during capture."""

    def __init__(
        self, model, count, *, device="cuda:0", terrain=None, power=hydraulic.RATED, priority=None
    ):
        if type(count) is not int or count < 1:
            raise ValueError("Expected a positive world count")
        if (model.nq, model.nv, model.nu) != (21, 20, 14) or not model.nkey:
            raise ValueError("Expected a tracked machine model with a starting keyframe")
        if not pumps.AUXILIARY < power <= hydraulic.RATED:
            raise ValueError("Expected shaft power above auxiliaries and within the engine rating")
        priority = np.zeros((6, 2), bool) if priority is None else np.asarray(priority)
        if priority.shape != (6, 2) or priority.dtype != bool:
            raise ValueError("Expected a priority mask for twelve ports")
        self._priority = sum(1 << int(i) for i in np.flatnonzero(priority))
        self._power = power
        self.model = model
        self.count = count
        self.dt = model.opt.timestep
        self.terrain = terrain
        self.device = wp.get_device(device)
        if not self.device.is_cuda:
            raise ValueError("Batch requires a CUDA device")
        if isinstance(terrain, Terrain) and (
            terrain.count != count
            or terrain.device != self.device
            or terrain.model is not model
            or terrain.dt != self.dt
        ):
            raise ValueError("Terrain must match the model, timestep, device and world count")
        if terrain is None and model.nhfield:
            raise ValueError("The digging model requires terrain")
        with wp.ScopedDevice(self.device):
            self._clearance = Clearance(model).cuda()
            self.m = mjw.put_model(model)
            self.m.opt.deterministic = mjw.DeterminismType.CONTACTS | mjw.DeterminismType.CONSTRAINT
            self.d = mjw.make_data(model, nworld=count, nconmax=128, njmax=400)
            self._cursor = wp.empty(count, dtype=int)
            self._before = wp.empty_like(self.d.qpos)
            self._acc = wp.zeros_like(self.d.qvel)
            self._inertia = wp.empty_like(self.d.qvel)
            self._measured_inertia = wp.empty_like(self.d.qvel)
            self._history = wp.empty(count, dtype=gpu.Observer)
            self._position = wp.empty(count, dtype=gpu.Six)
            self._samples = wp.empty(count, dtype=gpu.Sample)
            packed = wp.types.vector(hydraulic.SAMPLE.itemsize // 8, wp.float64)
            self.oil = self._samples.view(packed).view(wp.float64)
            self.monitor = Monitor(terrain) if isinstance(terrain, Terrain) else None
            self._status = wp.empty((count, 4), dtype=int)
            self._packed = wp.empty((count, 61), dtype=wp.float64)
            self._commands = None
            self._graph = None
            self._end_graph = None
            self._block_graphs = {}
            self._audit_id = None
            self._cut_id = None
            self.reset()

    def reset(self, mask=None):
        """Restore keyframe zero, solver history and static-load pressures in selected worlds."""
        if mask is not None and (
            not isinstance(mask, np.ndarray) or mask.shape != (self.count,) or mask.dtype != bool
        ):
            raise ValueError("Expected a boolean reset mask with one entry per world")
        with wp.ScopedDevice(self.device):
            keys = np.zeros(self.count, np.int32)
            if mask is not None:
                keys[~mask] = -1
            key = wp.array(keys, dtype=int)
            mjw.reset_data_keyframe(self.m, self.d, key)
            mjw.fwd_kinematics(self.m, self.d)
            mjw.com_vel(self.m, self.d)
            mjw.rne(self.m, self.d)
            wp.launch(
                gpu.initialize,
                self.count,
                [key, self.d.qpos, self.d.qfrc_bias, self._samples, self._history],
            )
            if self.terrain is not None:
                self.terrain.reset(mask)
            if self.monitor is not None:
                self.monitor.reset(self.d, self._samples, self._power, key)

    def record_cuts(self, enabled):
        if enabled != (self.terrain.tool.cut_kg is not None):
            self._graph = self._end_graph = self._commands = None
            self._block_graphs = {}
            self.terrain.tool.record_cuts(enabled)

    def _emit_step(self, commands):
        d = self.d
        observe = self.terrain is not None and commands.shape[2] == 6
        mjw.step1(self.m, d)
        self._clearance(d)
        if self.terrain is not None:
            d.qfrc_applied.zero_()
            d.xfrc_applied.zero_()
            self.terrain.apply(d)
        if observe:
            wp.launch(
                gpu.rate_change,
                (self.count, 4),
                [self.dt, d.qvel, self._history, self._acc],
            )
            mjw.mul_m(self.m, d, self._measured_inertia, self._acc)
        if commands.shape[2] == 6:
            wp.launch(
                gpu.acceleration,
                (self.count, 4),
                [self._cursor, commands, d.qpos, d.qvel, self._acc],
            )
            mjw.mul_m(self.m, d, self._inertia, self._acc)
        wp.launch(
            gpu.apply,
            self.count,
            [
                self.dt,
                self._power,
                self._priority,
                self._cursor,
                commands,
                d.qpos,
                d.qvel,
                d.qfrc_bias,
                observe,
                self._history,
                self._measured_inertia,
                self._inertia,
                self._samples,
                self._position,
                d.ctrl,
            ],
        )
        wp.copy(self._before, d.qpos)
        if self.monitor is not None:
            self.monitor.begin()
        mjw.step2(self.m, d)
        wp.launch(
            gpu.settle,
            self.count,
            [
                self.dt,
                self._position,
                self._before,
                d.qpos,
                d.qvel,
                d.ctrl,
                self._samples,
                d.overflow,
            ],
        )
        if self.monitor is not None:
            self.monitor.observe()

    def _emit_end(self):
        d = self.d
        mjw.kinematics(self.m, d)
        self._clearance(d)
        if isinstance(self.terrain, Terrain):
            t = self.terrain
            t._motion(d)
            wp.launch(
                _bounds,
                t.count,
                [t.pose, t.height, t.dx, *t.bounds, t.invalid],
                device=self.device,
            )
            t.screen.observe()
            wp.launch(
                _pack_end_terrain,
                self.count,
                [
                    d.overflow,
                    t.invalid,
                    t.screen.guard,
                    t.tool._flight.error,
                    d.qpos,
                    d.qvel,
                    self._samples,
                    t.screen.peak,
                    self.monitor.totals,
                    self._status,
                    self._packed,
                ],
            )

    def _capture(self, commands):
        with wp.ScopedCapture() as capture:
            self._emit_step(commands)
        return capture.graph

    def _capture_end(self):
        with wp.ScopedCapture() as capture:
            self._emit_end()
        return capture.graph

    def _capture_block(self, commands, steps):
        with wp.ScopedCapture() as capture:
            self._cursor.zero_()
            for _ in range(steps):
                self._emit_step(commands)
            self._emit_end()
        return capture.graph

    def _raise_terrain_status(self, status):
        flags = status[:, 0]
        if (flags & CLEARANCE_BIT).any():
            raise RuntimeError("Insufficient machine clearance. Discard run.")
        invalid = np.flatnonzero(status[:, 1])
        if invalid.size:
            raise RuntimeError(
                f"Outside the soil bed, overturned or grounded in worlds {invalid}. Discard run."
            )
        guard = status[:, 2]
        if guard.any():
            for i, part in enumerate(("arm", "boom", "upper")):
                worlds = np.flatnonzero(guard & (1 << i))
                if worlds.size:
                    raise RuntimeError(
                        f"Invalid unsupported soil contact on {part} in worlds {worlds}. Discard run."
                    )
        errors = status[:, 3]
        if errors.any():
            reasons = (
                "",
                "invalid soil state",
                "soil packet overflow",
                "soil outside bed",
                "insufficient soil impact energy",
            )
            w = int(np.argmax(errors))
            raise RuntimeError(f"World {w}: {reasons[errors[w]]}. Discard this run.")
        if flags.any():
            check_balance(flags)
            raise RuntimeError(f"CUDA overflow or invalid state (flags {flags}). Discard run.")

    def _check_status(self, *, observe=False):
        if isinstance(self.terrain, Terrain):
            if observe:
                packed = self._packed.numpy()
                self._raise_terrain_status(packed[:, :4].astype(np.int32))
                return (
                    packed[:, 4:25],
                    packed[:, 25:45],
                    packed[:, 45:57].reshape(self.count, 6, 2),
                    packed[:, 57:59].astype(np.float32),
                    packed[:, 59],
                    packed[:, 60],
                )
            self._raise_terrain_status(self._status.numpy())
            return None
        flags = self.d.overflow.numpy()
        if (flags & CLEARANCE_BIT).any():
            raise RuntimeError("Insufficient machine clearance. Discard run.")
        if flags.any():
            check_balance(flags)
            raise RuntimeError(f"CUDA overflow or invalid state (flags {flags}). Discard run.")
        return None

    def run(self, commands, *, valves=False, observe=False):
        """Upload one [steps, worlds, 6] target or [steps, worlds, 6, 2] valve block."""
        data = np.asarray(commands, dtype=np.float64, order="C")
        shape = (self.count, 6, 2) if valves else (self.count, 6)
        if data.shape[1:] != shape or not len(data) or not np.isfinite(data).all():
            raise ValueError(f"Expected one or more finite command frames of shape {shape}")
        if valves:
            if (data < 0).any() or (data > transmission.LIMIT).any():
                raise ValueError("Expected valve pressures within port limits")
        else:
            angles = data[:, :, 1:4]
            if (angles < _JOINT_LO - LIMIT_TOLERANCE).any() or (
                angles > _JOINT_HI + LIMIT_TOLERANCE
            ).any():
                raise ValueError("Expected joint targets within travel")
        data = data.reshape(len(data), self.count, -1)
        steps = len(data)
        audit_id = id(self.monitor.audit) if self.monitor is not None else None
        cut_id = id(self.terrain.tool.cut_kg) if isinstance(self.terrain, Terrain) else None
        with wp.ScopedDevice(self.device):
            buffer = self._commands
            if (
                buffer is None
                or buffer.shape[2] != data.shape[2]
                or buffer.shape[0] < steps
                or audit_id != self._audit_id
                or cut_id != self._cut_id
            ):
                buffer = wp.empty(data.shape, dtype=wp.float64)
                self._commands = buffer
                self._audit_id = audit_id
                self._cut_id = cut_id
                self._graph = self._capture(buffer)
                self._end_graph = self._capture_end()
                self._block_graphs = {}
            buffer[:steps].assign(data)
            if steps in _BLOCK_SIZES:
                key = (data.shape[2], steps)
                block = self._block_graphs.get(key)
                if block is None:
                    block = self._capture_block(buffer, steps)
                    self._block_graphs[key] = block
                wp.capture_launch(block)
            else:
                self._cursor.zero_()
                for _ in range(steps):
                    wp.capture_launch(self._graph)
                wp.capture_launch(self._end_graph)
            return self._check_status(observe=observe)

    def snapshot(self):
        """Copy the current poses, velocities, actuator torques and oil samples to the host."""
        with wp.ScopedDevice(self.device):
            q, v, ctrl = (
                a.numpy().astype(np.float64) for a in (self.d.qpos, self.d.qvel, self.d.ctrl)
            )
            return q, v, ctrl, self.oil.numpy().view(hydraulic.SAMPLE).reshape(self.count)
