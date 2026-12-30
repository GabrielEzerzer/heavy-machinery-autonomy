"""CUDA-resident hydraulic cycles with independent inputs and keyframe resets."""

from contextlib import nullcontext

import mujoco_warp as mjw
import numpy as np
import warp as wp

from hma.machine.kinematics import JOINT_LIMITS, LIMIT_TOLERANCE
from hma.world import gpu_hydraulic as gpu
from hma.world import hydraulic, pumps, transmission
from hma.world.clearance import Clearance
from hma.world.fuse import WARP, Fused
from hma.world.monitor import Monitor, Totals, raise_fault
from hma.world.newton import Newton
from hma.world.terrain import SOIL, Terrain

wp.set_module_options({"enable_backward": False})


_NQ, _NV = 21, 20
_NO_CONTACT = (
    "_primitive_narrowphase",
    "_efc_contact_init",
    "_efc_contact_jac_dense",
    "_efc_contact_update",
    "_update_gradient_JTCJ_dense",
)
_APART = "_overlap", "_relax_cuda", "_press"
_BLOCK = 8


@wp.struct
class Report:
    fault: int
    q: wp.types.vector(_NQ, float)
    v: wp.types.vector(_NV, float)
    pressure: gpu.Ports
    peak: wp.vec2
    sin_half_tilt_sq: wp.float64
    longest: int


@wp.kernel
def _collect(
    q: wp.array2d[float],
    v: wp.array2d[float],
    oil: wp.array[gpu.Sample],
    overflow: wp.array[int],
    invalid: wp.array[wp.bool],
    guard: wp.array[int],
    error: wp.array[int],
    peak: wp.array2d[float],
    totals: wp.array[Totals],
    report: wp.array[Report],
):
    w = wp.tid()
    r = Report()
    r.fault = overflow[w]
    for i in range(_NQ):
        r.q[i] = q[w, i]
    for i in range(_NV):
        r.v[i] = v[w, i]
    r.pressure = oil[w].pressure
    if totals:
        r.fault = r.fault | guard[w] | error[w] | int(invalid[w])
        r.peak = wp.vec2(peak[w, 0], peak[w, 1])
        r.sin_half_tilt_sq = totals[w].sin_half_tilt_sq
        r.longest = totals[w].longest
    report[w] = r


@wp.kernel
def _add_velocity(v: wp.array2d[float], total: wp.array2d[wp.float64]):
    w, i = wp.tid()
    total[w, i] += wp.float64(v[w, i])


class Batch:
    """Advance tracked machines together. A terrain hook enqueues its kernels during capture.

    Every batch has its own stream, so the device can run the blocks of several at once. Outside
    launch and collect all of its work is finished, and its arrays can be read on any stream.
    """

    def __init__(
        self, model, count, *, device="cuda:0", terrain=None, power=hydraulic.RATED, priority=None
    ):
        if type(count) is not int or count < 1:
            raise ValueError("Expected a positive world count")
        if (model.nq, model.nv, model.nu) != (_NQ, _NV, 14) or not model.nkey:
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
        self._stream, self._beside = wp.Stream(self.device), wp.Stream(self.device)
        with wp.ScopedStream(self._stream):
            self._clearance = Clearance(model).cuda()
            self.m = mjw.put_model(model)
            self.m.opt.deterministic = mjw.DeterminismType.CONTACTS | mjw.DeterminismType.CONSTRAINT
            self._collides = bool((model.geom_contype | model.geom_conaffinity).any())
            rows = 400 if self._collides else model.neq + model.nv + model.njnt
            self.d = mjw.make_data(model, nworld=count, nconmax=128, njmax=rows)
            if not self._collides:
                self.m.block_dim.linesearch_iterative = -(-rows // WARP) * WARP
            self._cursor = wp.empty(count, dtype=int)
            self._before = wp.empty_like(self.d.qpos)
            self._acc = wp.zeros_like(self.d.qvel)
            self._inertia = wp.empty_like(self.d.qvel)
            self._measured_inertia = wp.empty_like(self.d.qvel)
            self._history = wp.empty(count, dtype=gpu.Observer)
            self._position = wp.empty((count, 6), dtype=wp.float64)
            self._predicted = wp.empty_like(self._position)
            self._known = wp.full((count, 4), wp.vec3d(np.nan), dtype=wp.vec3d)
            self._speed = wp.empty_like(self.d.qvel)
            self._lag = wp.zeros(count, dtype=wp.float64)
            self._samples = wp.empty(count, dtype=gpu.Sample)
            packed = wp.types.vector(hydraulic.SAMPLE.itemsize // 8, wp.float64)
            self.oil = self._samples.view(packed).view(wp.float64)
            self.monitor = Monitor(terrain) if isinstance(terrain, Terrain) else None
            self._report = wp.empty(count, dtype=Report)
            self._commands = self._end = self._copied = self._fused = None
            self._graphs = {}
            self._host, self._wanted, self.soil = {}, (), {}
            self._running = False
            self._velocity_sum = None
            self.reset()

    def reset(self, mask=None):
        """Restore keyframe zero, solver history and static-load pressures in selected worlds."""
        if mask is not None and (
            not isinstance(mask, np.ndarray) or mask.shape != (self.count,) or mask.dtype != bool
        ):
            raise ValueError("Expected a boolean reset mask with one entry per world")
        with wp.ScopedStream(self._stream):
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
                [
                    key,
                    self.d.qpos,
                    self.d.qfrc_bias,
                    self._samples,
                    self._history,
                    self.d.qvel,
                    self._speed,
                ],
            )
            if self.terrain is not None:
                self.terrain.reset(mask)
            if self.monitor is not None:
                self.monitor.reset(self.d, self._samples, self._lag, self._power, key)
            if self._velocity_sum is not None:
                for w in np.flatnonzero(keys == 0).tolist():
                    self._velocity_sum[w].zero_()
            self._gather()
            self.report = self._report.numpy()

    def __del__(self):
        """Let a block in flight end before the memory it writes to is freed."""
        if getattr(self, "_running", False):
            self.wait()

    def wait(self):
        """Let a block in flight end and drop what it reports."""
        if self._running:
            wp.synchronize_stream(self._stream)
            self._running = False

    def record_steps(self, enabled):
        """Keep what every physics step cuts and the sum of the solver's velocities."""
        if enabled != (self._velocity_sum is not None):
            self._commands = None
            self.terrain.tool.record_cuts(enabled)
            with wp.ScopedStream(self._stream):
                shape = self.count, _NV
                self._velocity_sum = wp.zeros(shape, dtype=wp.float64) if enabled else None

    def take_velocity(self, steps):
        """Average the velocities of the physics steps since the last call or reset."""
        with wp.ScopedStream(self._stream):
            mean = self._velocity_sum.numpy() / steps
            self._velocity_sum.zero_()
        return mean

    def _joined(self):
        """Join the small launches of a step into a few kernels with the same operations.

        Only for a machine on soil. One on hard ground also needs the engine's own contacts.
        """
        if self._collides:
            return nullcontext()
        if self._fused is not None:
            return self._fused
        constants = {
            a.ptr: a.numpy()
            for a in vars(self.m).values()
            if isinstance(a, wp.array) and a.size and wp.types.type_is_int(a.dtype)
        }
        solvers = Newton(self.m, self.d).table()
        work = _NO_CONTACT, constants, 4, solvers, _APART, self._beside
        self._fused = Fused(self.count, *work)
        return self._fused

    def _capture(self, commands, steps):
        """Record steps in a row, so that the card starts them all at once."""
        with wp.ScopedCapture() as capture, self._joined():
            for _ in range(steps):
                self._step(commands)
        return capture.graph

    def _step(self, commands):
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
        wp.launch_tiled(
            gpu.apply,
            dim=self.count,
            inputs=[
                self.dt,
                gpu.exact_rate(self.dt),
                self._power,
                self._priority,
                self._cursor,
                commands,
                d.qpos,
                d.qvel,
                self._speed,
                d.qfrc_bias,
                observe,
                self._history,
                self._measured_inertia,
                self._inertia,
                self.oil,
                self._known,
                self._position,
                self._predicted,
                d.ctrl,
            ],
            block_dim=gpu.LANES,
        )
        wp.copy(self._before, d.qpos)
        wp.copy(self._speed, d.qvel)
        if self.monitor is not None:
            self.monitor.begin()
        mjw.step2(self.m, d)
        if self._velocity_sum is not None:
            wp.launch(_add_velocity, self._velocity_sum.shape, [d.qvel, self._velocity_sum])
        wp.launch_tiled(
            gpu.settle,
            dim=self.count,
            inputs=[
                self.dt,
                gpu.exact_rate(self.dt),
                self._position,
                self._predicted,
                self._known,
                self._before,
                d.qpos,
                d.qvel,
                d.ctrl,
                self.oil,
                self._lag,
                d.overflow,
            ],
            block_dim=gpu.LANES,
        )
        if self.monitor is not None:
            self.monitor.observe()

    def _gather(self):
        """Pack what every world reports after a step, so the host needs one transfer."""
        t, d = self.terrain, self.d
        soil = [None] * 5
        if self.monitor is not None:
            soil = [t.invalid, t.screen.guard, t.tool._flight.error, t.screen.peak]
            soil.append(self.monitor.totals)
        inputs = [d.qpos, d.qvel, self._samples, d.overflow, *soil, self._report]
        wp.launch(_collect, self.count, inputs)

    def _capture_end(self):
        """Check the pose and weigh the bed after the last step before gathering the reports."""
        with wp.ScopedCapture() as capture, self._joined():
            mjw.kinematics(self.m, self.d)
            self._clearance(self.d)
            if self.monitor is not None:
                self.terrain.pose_end(self.d)
                if self.monitor.audit is not None:
                    self.monitor.audit.end(self.d.overflow)
            self._gather()
        return capture.graph

    def run(self, commands, *, valves=False):
        """Upload one [steps, worlds, 6] target or [steps, worlds, 6, 2] valve block."""
        if self.advance(commands, valves=valves)["fault"].any():
            raise_fault(self.d.overflow.numpy(), self.terrain if self.monitor is not None else None)

    def advance(self, commands, *, valves=False):
        """Take the same block as run. Return each world's report, leaving its faults to the caller.

        The host copy also stays in self.report until the next reset or step.
        """
        self.launch(commands, valves=valves)
        return self.collect()

    def launch(self, commands, *, valves=False, soil=()):
        """Start the block and return at once. Collect it before launching or resetting again.

        soil names arrays to bring to the host with the report: height, compaction, inventory
        and airborne. Other batches can use the device before this one is collected.
        """
        data = np.asarray(commands, dtype=np.float64, order="C")
        shape = (self.count, 6, 2) if valves else (self.count, 6)
        if data.shape[1:] != shape or not len(data) or not np.isfinite(data).all():
            raise ValueError(f"Expected one or more finite command frames of shape {shape}")
        if valves:
            if (data < 0).any() or (data > transmission.LIMIT).any():
                raise ValueError("Expected valve pressures within port limits")
        else:
            lo, hi = np.array(list(JOINT_LIMITS.values())).T
            angles = data[:, :, 1:4]
            if (angles < lo - LIMIT_TOLERANCE).any() or (angles > hi + LIMIT_TOLERANCE).any():
                raise ValueError("Expected joint targets within travel")
        data = data.reshape(len(data), self.count, -1)
        if set(soil) - set(SOIL):
            raise ValueError(f"Expected soil arrays among {SOIL}")
        with wp.ScopedStream(self._stream):
            buffer = self._commands
            if buffer is None or buffer.shape[2] != data.shape[2] or buffer.shape[0] < len(data):
                buffer = wp.empty(data.shape, dtype=wp.float64)
                self._graphs.clear()
                self._commands = buffer
            self._running = True
            try:
                self._queue(data, soil)
            except BaseException:
                self.wait()
                raise

    def _queue(self, data, soil):
        """Hand the device one block and the copies of what it reports."""
        self._commands[: len(data)].assign(data)
        self._cursor.zero_()
        blocks, rest = divmod(len(data), _BLOCK)
        for steps in [_BLOCK] * blocks + [1] * rest:
            if steps not in self._graphs:
                self._graphs[steps] = self._capture(self._commands, steps)
            wp.capture_launch(self._graphs[steps])
        if self._end is None:
            self._end = self._capture_end()
        wp.capture_launch(self._end)
        self._wanted = tuple(soil)
        for name in ("report", *self._wanted):
            source = self._report
            if name in SOIL:
                source = getattr(self.terrain if name in SOIL[:2] else self.terrain.tool, name)
            if name not in self._host:
                self._host[name] = wp.empty_like(source, device="cpu", pinned=True)
            wp.copy(self._host[name], source)
        self._copied = wp.record_event()

    def collect(self):
        """Wait for the launched block alone and return each world's report."""
        wp.synchronize_event(self._copied)
        self._running = False
        self.report = self._host["report"].numpy().copy()
        self.soil = {name: self._host[name].numpy().copy() for name in self._wanted}
        return self.report

    def snapshot(self):
        """Copy the current poses, velocities, actuator torques and oil samples to the host."""
        with wp.ScopedStream(self._stream):
            q, v, ctrl = (
                a.numpy().astype(np.float64) for a in (self.d.qpos, self.d.qvel, self.d.ctrl)
            )
            return q, v, ctrl, self.oil.numpy().view(hydraulic.SAMPLE).reshape(self.count)
