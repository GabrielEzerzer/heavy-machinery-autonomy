"""Many one-world trials in one CUDA batch, each with its own site, clock, faults and score.

Worlds share every physics step, so none can pause. An idle world waits at the starting pose.
"""

from functools import partial
from types import SimpleNamespace

import numpy as np

from hma.world.cutting import Cutting
from hma.world.dig import FPS
from hma.world.monitor import ContactScreen, Monitor, raise_fault, support
from hma.world.scenario import Scenario
from hma.world.sensors import Sensors, observe
from hma.world.terrain import Terrain
from hma.world.trials import _MAX, _MIN, Trials, _check, _check_camera, _targets


def _views(source, i, *names):
    return SimpleNamespace(**{name: getattr(source, name)[i : i + 1] for name in names})


def _engine(batch, i):
    """World i of the batch, shaped like a batch of one. Its arrays alias the batch memory."""
    whole = batch.terrain
    t = _views(whole, i, "height", "compaction", "invalid")
    t.device = whole.device
    t.tool = _views(whole.tool, i, "inventory", "airborne", "particles")
    t.tool._flight = _views(whole.tool._flight, i, "error")
    t.tool.check = partial(Cutting.check, t.tool)
    t.screen = _views(whole.screen, i, "guard")
    t.screen.check = partial(ContactScreen.check, t.screen)
    t.check = partial(Terrain.check, t)
    m = _views(batch.monitor, i, "totals")
    m.dt = batch.monitor.dt
    m.read = partial(Monitor.read, m)
    m.audit = _views(batch.monitor.audit, i, "initial")
    flags = batch.d.overflow[i : i + 1]
    return SimpleNamespace(
        terrain=t,
        monitor=m,
        check=lambda: raise_fault(flags.numpy(), t),
        record_cuts=lambda enabled: None,
    )


class _World(Trials):
    """One world's attempt, scored and saved by the one-world trial code."""

    def __init__(self, block, i):
        self.__dict__.update(vars(block))
        self.count, self._index = 1, i
        self._engine = _engine(block._engine, i)
        self._terrain = self._engine.terrain
        self._traces = []

    def begin(self, job, views):
        self._begin((job,))
        self._sensors = [Sensors(job.rng(10), ideal=self.ideal)]
        bed = job.bed(self.dx)[None]
        self._terrain.height.assign(bed)
        self._engine.monitor.audit.initial.assign(bed.sum(axis=(1, 2), dtype=float))
        if self.camera:
            self._film(job, views)
        self._active = True

    def fail(self, error):
        """End this attempt alone and return the reason."""
        reason = str(error).replace("in worlds [0]", f"in worlds [{self._index}]")
        self._failed(type(error)(reason))
        self.close()
        return self._attempt["reason"]


class Worlds:
    """Reset, finish and stop worlds one at a time while step advances all of them.

    A simulation fault ends only that world's attempt. An error of the shared physics step ends
    every attempt. After an attempt ends, its soil stays readable until the next step or reset.
    With a camera, every world has its own exposure clock, delay and noise. They take turns to draw.
    """

    def __init__(
        self,
        count,
        *,
        device="cuda:0",
        horizon=72 * FPS,
        camera=False,
        depth=False,
        colour=True,
        **settings,
    ):
        if device == "cpu":
            raise ValueError("Expected a CUDA device")
        _check_camera(camera, depth, colour)
        block = Trials(count, device=device, horizon=horizon, **settings)
        block.camera, block.depth, block.colour = camera, depth, colour
        self._stage, self._views = block, None
        self.count, self.horizon = count, horizon
        self.terrain = block._terrain
        self._batch = block._engine
        self._worlds = [_World(block, i) for i in range(count)]
        self._parked = np.zeros(count, bool)
        self._ready = np.r_[block.model.key_qpos[0, 7:11], 0, 0]
        self._repeat = block.hz // FPS
        self._material = block.material

    @property
    def active(self):
        return np.array([w._active for w in self._worlds])

    @property
    def tick(self):
        return np.array([w.tick if w._jobs else 0 for w in self._worlds])

    def state(self):
        """Positions and velocities of every world after the last step or reset."""
        report = self._batch.report
        return report["q"].astype(float), report["v"].astype(float)

    def _shared(self, operation, *args):
        try:
            return operation(*args)
        except BaseException as error:
            for world in self._worlds:
                if world._active:
                    world._failed(error)
                    world.close()
            self._parked[:] = False
            self._close_views()
            raise

    def _close_views(self):
        if self._views is not None:
            self._views.close()
            self._views = None

    def _restore(self, requested=()):
        """Return the requested worlds, and idle ones that moved, to the starting pose."""
        mask = ~self.active & ~self._parked
        mask[list(requested)] = True
        if mask.any():
            self._batch.reset(mask)
            self._parked |= mask

    def reset(self, jobs):
        """Start one attempt per {world: scenario} and return their first packets."""
        jobs = dict(jobs)
        if not jobs or any(
            not isinstance(i, int | np.integer)
            or isinstance(i, bool)
            or not 0 <= i < self.count
            or not isinstance(job, Scenario)
            or job.material != self._material
            for i, job in jobs.items()
        ):
            raise ValueError("Expected matching scenarios keyed by world")
        return self._shared(self._reset, jobs)

    def _reset(self, jobs):
        for i in jobs:
            self._worlds[i].close()
        self._restore(jobs)
        stage = self._stage
        if stage.camera and self._views is None:
            from hma.world.camera import Views

            self._views = Views(stage, colour=stage.colour, depth=stage.depth)
        for i, job in jobs.items():
            self._parked[i] = False
            self._worlds[i].begin(job, self._views)
        return self._observe(list(jobs), {})

    def _observe(self, live, faults):
        packets = self._sense(live, faults)
        if self._stage.camera and packets:
            self._photograph(packets, faults)
        return packets

    def _photograph(self, packets, faults):
        """Add each world's delivered images, reading the soil once for all that expose now."""
        from hma.world.camera import pose

        t, r = self.terrain, self._batch.report
        if any(self._worlds[i]._camera.exposing for i in packets):
            soil = [a.numpy() for a in (t.height, t.tool.inventory, t.tool.particles)]
        for i in list(packets):
            world = self._worlds[i]
            try:
                if world._camera.exposing:
                    pose(self._stage, r["q"][i], r["v"][i], *(a[i] for a in soil))
                packets[i].update(world._camera.observe(world.tick))
            except ValueError as error:
                del packets[i]
                faults[i] = world.fail(error)

    def _sense(self, live, faults):
        worlds, r = [self._worlds[i] for i in live], self._batch.report[live]

        def read(chosen):
            sensors = [w._sensors[0] for w in worlds[chosen]]
            ticks = [w.tick for w in worlds[chosen]]
            return observe(sensors, ticks, *(r[k][chosen] for k in ("q", "v", "pressure")))

        try:
            return dict(zip(live, read(slice(None)), strict=True))
        except ValueError:
            packets = {}
        for k, i in enumerate(live):
            try:
                (packets[i],) = read(slice(k, k + 1))
            except ValueError as error:
                faults[i] = worlds[k].fail(error)
        return packets

    def step(self, actions):
        """Advance every active world by one decision. Return packets and faults keyed by world.

        Take one row of targets per world and ignore the rows of idle ones. Refuse the whole
        call before anything moves if no world is active, one is spent or a target is invalid.
        """
        active = self.active
        live = np.flatnonzero(active).tolist()
        if not live:
            raise RuntimeError("Reset a world before stepping")
        spent = [i for i in live if self._worlds[i].tick >= self.horizon]
        if spent:
            raise RuntimeError(f"Finish or stop worlds {spent} at their horizon before stepping")
        actions = np.ma.asarray(actions)
        if actions.shape != (self.count, 6):
            raise ValueError(f"Expected targets of shape {(self.count, 6)}")
        issued = np.tile(self._ready, (self.count, 1))
        issued[live] = _targets(actions[live], len(live))
        return self._shared(self._step, live, issued)

    def _step(self, live, issued):
        self._restore()
        targets = np.clip(issued, _MIN, _MAX)
        for i in live:
            self._worlds[i]._issued.append(issued[i])
            self._worlds[i]._actions.append(targets[i])
        report = self._batch.advance(np.repeat(targets[None], self._repeat, axis=0))
        self._parked &= report["fault"] == 0
        faults = {}
        for i in np.flatnonzero(report["fault"]).tolist():
            if i in live:
                self._judge(i, faults, self._worlds[i]._engine.check)
        live = [i for i in live if i not in faults]
        for i in live:
            world, peak = self._worlds[i], report["peak"][i]
            world.tick += 1
            rose = peak > world._peaks[0]
            if rose.any():
                world._peak_ticks[0, rose] = world.tick
            world._peaks[0] = peak
        held = support(report[live], self.terrain.dt)
        try:
            _check(held)
        except RuntimeError:
            for k, i in enumerate(live):
                self._judge(i, faults, _check, {n: v[k : k + 1] for n, v in held.items()})
            live = [i for i in live if i not in faults]
        return self._observe(live, faults), faults

    def _judge(self, i, faults, check, *args):
        try:
            check(*args)
        except RuntimeError as error:
            faults[i] = self._worlds[i].fail(error)

    def finish(self, world, *, claimed=False):
        """End one attempt and return its private score."""
        return self._worlds[world].finish(claimed=np.array([claimed]))[0]

    def stop(self, *worlds, reason=None):
        """End attempts without scoring them."""
        for i in worlds:
            self._worlds[i].close(reason=reason)

    def save_inputs(self, world, path):
        """Save one attempt as a single trial, which replays alone."""
        self._worlds[world].save_inputs(path)

    def close(self, *, reason=None):
        self.stop(*range(self.count), reason=reason)
        self._close_views()
