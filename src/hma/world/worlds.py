"""Many one-world trials in one CUDA batch, each with its own site, clock, faults and score.

Worlds share every physics step, so none can pause. An idle world waits at the starting pose.
"""

from functools import partial
from types import SimpleNamespace

import numpy as np

from hma.world.cutting import Cutting
from hma.world.dig import FPS
from hma.world.faults import Failure
from hma.world.monitor import ContactScreen, Monitor, raise_fault, support
from hma.world.scenario import Scenario
from hma.world.sensors import UNREADABLE, Sensors, measure, observe, readable, signals
from hma.world.terrain import SOIL, Terrain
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
        record_steps=lambda enabled: None,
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
        reason = reason.replace("World 0:", f"World {self._index}:")
        failure = type(error)(reason)
        self._failed(failure)
        self.close()
        return Failure(failure)


def _signals(rows):
    return rows["q"], rows["v"], rows["pressure"]


class Worlds:
    """Reset, finish and stop worlds one at a time while step advances all of them.

    step is send, receive and packets in one call. Apart, they let the device work on one block
    of worlds while the host reads another, or on the next decision while it reads the last.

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
        self.soil_properties = block.soil
        self._batch = block._engine
        self._worlds = [_World(block, i) for i in range(count)]
        self._parked = np.zeros(count, bool)
        self._ready = np.r_[block.model.key_qpos[0, 7:11], 0, 0]
        self._repeat = block.hz // FPS
        self._material = block.material
        self._sent = self._due = None

    @property
    def active(self):
        return np.array([w._active for w in self._worlds])

    @property
    def tick(self):
        return np.array([w.tick if w._jobs else 0 for w in self._worlds])

    def contact_peaks(self, world):
        """Largest runner and steel depths in metres through the last recorded contact sample."""
        self._settled()
        return self._worlds[world].contact_peaks()

    def state(self):
        """Positions and velocities of every world after the last step or reset."""
        self._settled()
        report = self._batch.report
        return report["q"].astype(float), report["v"].astype(float)

    def _settled(self):
        if self._sent is not None:
            raise RuntimeError("Receive the decision in flight first")

    def _read(self):
        if self._due is not None:
            raise RuntimeError("Read the packets of the decision before first")

    @property
    def soil(self):
        """The soil arrays that were asked for with the last decision received, by name."""
        return self._batch.soil

    def _shared(self, operation, *args):
        try:
            return operation(*args)
        except BaseException as error:
            self._sent = self._due = None
            try:
                for world in self._worlds:
                    if world._active:
                        world._failed(error)
                        world.close()
                self._parked[:] = False
                self._close_views()
            finally:
                self._batch.wait()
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
        self._settled()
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
        return self._observe(*self._sample(list(jobs), {}))

    def _photograph(self, live, faults):
        """The images each world delivers now, before another decision can move the soil."""
        if not self._stage.camera:
            return {}
        from hma.world.camera import pose

        t, r = self.terrain, self._batch.report
        if any(self._worlds[i]._camera.exposing for i in live):
            soil = [a.numpy() for a in (t.height, t.tool.inventory, t.tool.particles)]
        for i in live:
            world = self._worlds[i]
            if world._camera.exposing:
                try:
                    pose(self._stage, r["q"][i], r["v"][i], *(a[i] for a in soil))
                    world._camera.expose()
                except ValueError as error:
                    faults[i] = world.fail(error)
        images = {}
        for i in live:
            world = self._worlds[i]
            if i not in faults:
                try:
                    images[i] = world._camera.observe(world.tick)
                except ValueError as error:
                    faults[i] = world.fail(error)
        return images

    def _sample(self, live, faults):
        """Fail the worlds whose state cannot be read. Keep what the others need for a packet."""
        good = readable(*_signals(self._batch.report[live]))
        for i in np.array(live, int)[~good].tolist():
            faults[i] = self._worlds[i].fail(ValueError(UNREADABLE))
        images = self._photograph([i for i in live if i not in faults], faults)
        live = [i for i in live if i not in faults]
        worlds = [self._worlds[i] for i in live]
        sensors, ticks = [w._sensors[0] for w in worlds], [w.tick for w in worlds]
        return live, sensors, ticks, self._batch.report[live], images

    @staticmethod
    def _observe(live, sensors, ticks, rows, images):
        packets = dict(zip(live, observe(sensors, ticks, *_signals(rows)), strict=True))
        for i, seen in images.items():
            packets[i].update(seen)
        return packets

    @staticmethod
    def _measure(live, sensors, ticks, rows, images):
        return live, signals(*measure(sensors, ticks, *_signals(rows)))

    def step(self, actions):
        """Advance every active world by one decision. Return packets and faults keyed by world.

        Take one row of targets per world and ignore the rows of idle ones. Refuse the whole
        call before anything moves if no world is active, one is spent or a target is invalid.
        """
        self._read()
        self.send(actions)
        faults = self.receive()
        return self.packets(), faults

    def send(self, actions, *, soil=()):
        """Start one decision and return at once. Refuses the same calls as step.

        soil names the arrays to bring back with it: height, compaction, inventory and airborne.
        Until it is received, only the packets and soil of the decision before can be read.
        """
        self._settled()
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
        if set(soil) - set(SOIL):
            raise ValueError(f"Expected soil arrays among {SOIL}")
        issued = np.tile(self._ready, (self.count, 1))
        issued[live] = _targets(actions[live], len(live))
        self._shared(self._send, live, issued, soil)

    def _send(self, live, issued, soil):
        self._restore()
        targets = np.clip(issued, _MIN, _MAX)
        for i in live:
            self._worlds[i]._issued.append(issued[i])
            self._worlds[i]._actions.append(targets[i])
        self._batch.launch(np.repeat(targets[None], self._repeat, axis=0), soil=soil)
        self._sent = live

    def receive(self):
        """Wait for the decision that was sent and return its faults.

        Faults are keyed by world. Each Failure carries the exception class in kind and
        the operating-limit flag in machine. An UnconfirmedLimit retains the reported
        message but a concurrent numerical fault makes machine false.
        Worlds can then finish, stop or reset as after a step, before or after packets is called.
        """
        if self._sent is None:
            raise RuntimeError("Send a decision first")
        self._read()
        return self._shared(self._receive)

    def _receive(self):
        live, report = self._sent, self._batch.collect()
        self._sent = None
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
        self._due = self._sample(live, faults)
        return faults

    def packets(self):
        """Return the packets of the last received decision once, keyed by world.

        A world that was reset since then still has the last packet of the attempt before.
        """
        if self._due is None:
            raise RuntimeError("Receive a decision first")
        due, self._due = self._due, None
        return self._shared(self._observe, *due)

    def readings(self):
        """What packets would return without images: the worlds read and one array per signal.

        Faster than packets with many worlds. Call one of the two for each decision.
        """
        if self._due is None:
            raise RuntimeError("Receive a decision first")
        due, self._due = self._due, None
        return self._shared(self._measure, *due)

    def _judge(self, i, faults, check, *args):
        try:
            check(*args)
        except RuntimeError as error:
            faults[i] = self._worlds[i].fail(error)

    def finish(self, world, *, claimed=False):
        """End one attempt and return its private score."""
        self._settled()
        return self._worlds[world].finish(claimed=np.array([claimed]))[0]

    def stop(self, *worlds, reason=None):
        """End attempts without scoring them."""
        self._settled()
        for i in worlds:
            self._worlds[i].close(reason=reason)

    def save_inputs(self, world, path):
        """Save one attempt as a single trial, which replays alone."""
        self._settled()
        self._worlds[world].save_inputs(path)

    def close(self, *, reason=None):
        """End every attempt. A decision in flight is waited for and dropped."""
        if self._sent is not None:
            self._sent = None
            self._parked[:] = False
            self._shared(self._batch.collect)
        self._due = None
        self.stop(*range(self.count), reason=reason)
        self._close_views()
