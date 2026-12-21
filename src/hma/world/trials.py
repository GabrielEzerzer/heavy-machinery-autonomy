"""Synchronous 32 Hz excavation trials. Only reset and step return controller inputs."""

import mujoco as mj
import numpy as np

from hma.machine.kinematics import JOINT_LIMITS, LIMIT_TOLERANCE
from hma.world.articulation import articulated_model, sync
from hma.world.dig import FPS, Dig
from hma.world.drive import SPEED
from hma.world.material import SOILS
from hma.world.scenario import Scenario
from hma.world.scoring import score
from hma.world.sensors import Sensors
from hma.world.surface import CELL_SIZES, update_surface

_LO, _HI = np.array(list(JOINT_LIMITS.values())).T


def _check(reading):
    if (reading["peak_tilt_rad"] > np.radians(20)).any():
        raise RuntimeError("Base tilt exceeded 20 degrees")
    if (reading["longest_unsupported_s"] >= 0.1).any():
        raise RuntimeError("Both tracks unsupported for 100 ms")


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
        horizon=72 * FPS,
    ):
        if type(count) is not int or count < 1 or type(horizon) is not int or horizon < 1:
            raise ValueError("Expected positive world and decision counts")
        if type(hz) is not int or hz not in (256, 512, 1024) or dx not in CELL_SIZES:
            raise ValueError("Unsupported physics rate or grid spacing")
        if material not in SOILS or (count != 1 and (camera or device == "cpu")):
            raise ValueError("Expected known soil and one world for CPU or RGB")
        self.count, self.device, self.material = count, device, material
        self.dx, self.hz, self.horizon = dx, hz, horizon
        self.ideal, self.camera = ideal, camera
        self._camera = None
        self._active = False
        if device == "cpu":
            self._cpu = Dig(device=device, dx=dx, hz=hz, material=material)
            self.model, self.data = self._cpu.model, self._cpu.data
            self._engine = self._cpu
        else:
            from hma.world.batch import Batch
            from hma.world.terrain import Terrain

            self.model = articulated_model(tracks=True, soil_dx=dx)
            self.model.opt.timestep = 1 / hz
            self.data = mj.MjData(self.model)
            terrain = Terrain(self.model, count, dx, device, SOILS[material])
            self._engine = Batch(self.model, count, device=device, terrain=terrain)
        self._terrain = self._engine.terrain

    def close(self):
        self._active = False
        if self._camera is not None:
            self._camera.close()
            self._camera = None

    def reset(self, jobs):
        jobs = tuple(jobs)
        if len(jobs) != self.count or any(
            not isinstance(j, Scenario) or j.material != self.material for j in jobs
        ):
            raise ValueError("Expected a matching scenario for every world")
        self.close()
        self._jobs = jobs
        self.tick = 0
        self._engine.reset()
        self._terrain.height.assign(np.stack([j.bed(self.dx) for j in jobs]))
        self._sensors = [Sensors(j.rng(10), ideal=self.ideal) for j in jobs]
        if self.camera:
            from hma.world.camera import Camera

            self._camera = Camera(self, jobs[0].rng(11), ideal=self.ideal)
        obs = self._observe()
        self._active = True
        return obs

    def _observe(self):
        if self.device == "cpu":
            q = self.data.qpos[None]
            v = self.data.qvel[None]
            pressure = self._cpu.circuit.sample["pressure"][None]
        else:
            q, v, _, oil = self._engine.snapshot()
            pressure = oil["pressure"]
        packets = [
            sensor.observe(self.tick, q[i], v[i], pressure[i])
            for i, sensor in enumerate(self._sensors)
        ]
        if self._camera is not None:
            self.data.qpos[:], self.data.qvel[:] = q[0], v[0]
            sync(self.model, self.data)
            update_surface(self.model, self._terrain.height.numpy()[0])
            packets[0].update(self._camera.observe(self.tick))
        return packets

    def step(self, actions):
        if not self._active or self.tick >= self.horizon:
            raise RuntimeError("Reset before stepping")
        a = np.asarray(actions)
        if (
            a.shape != (self.count, 6)
            or a.dtype.kind not in "iuf"
            or not np.isfinite(a).all()
            or (a[:, 1:4] < _LO - LIMIT_TOLERANCE).any()
            or (a[:, 1:4] > _HI + LIMIT_TOLERANCE).any()
            or (abs(a[:, 0]) > np.pi).any()
            or (abs(a[:, 4:]) > SPEED).any()
        ):
            raise ValueError("Expected reachable swing, boom, arm, bucket and belt targets")
        self._active = False
        commands = np.repeat(a[None].astype(float), self.hz // FPS, axis=0)
        if self.device == "cpu":
            self._cpu._cpu(commands[:, 0])
            sync(self.model, self.data)
            self._cpu._clearance.check(self.data)
            self._terrain.check_end(self.data)
        else:
            self._engine.run(commands)
        self.tick += 1
        _check(self._engine.monitor.read())
        packets = self._observe()
        self._active = True
        return packets

    def finish(self, *, claimed=None):
        """Close the rollout and score it privately. One bool per site records a finish claim."""
        if not self._active:
            raise RuntimeError("No valid rollout to score")
        if claimed is None:
            claimed = np.zeros(self.count, bool)
        claims = np.asarray(claimed)
        if claims.shape != (self.count,) or claims.dtype != bool:
            raise ValueError("Expected one boolean finish claim per world")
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
            row["time_s"] = self.tick / FPS
            row["claimed"] = bool(claims[i])
            row["false_finish"] = bool(claims[i] and not row["complete"])
            row["timeout"] = self.tick == self.horizon and not row["complete"] and not claims[i]
            results.append(row)
        return results
