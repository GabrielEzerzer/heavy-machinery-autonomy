"""Why a changed timestep moves the bucket in one public curl.

Every case starts from one saved state at the end of Cut 1, on 100 mm sand on the CPU, and follows
the same commands to frame 352. A bucket load trace can be imposed in place of the soil. The tracks
always stand on live ground. Each case is compared at the 32 Hz frame times.
"""

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import mujoco as mj
import numpy as np
import warp as wp

from hma.world import hydraulic
from hma.world.articulation import articulated_model, sync
from hma.world.clearance import Clearance
from hma.world.dig import FPS, schedule
from hma.world.flight import STREAMS
from hma.world.material import SAND
from hma.world.terrain import Terrain, _resistance

DX = 0.1
START, CURL, END = 304, 344, 352
FINE = 1024
PARTS = ("cut", "shell", "resistance", "payload")
COMMANDS = schedule()[0]


def arrays(owner, path="", seen=None):
    """Every Warp array reachable from the terrain, by path."""
    seen = set() if seen is None else seen
    found = {}
    if id(owner) in seen:
        return found
    seen.add(id(owner))
    names = getattr(getattr(owner, "_cls", None), "vars", None) or vars(owner)
    for name in names:
        value = getattr(owner, name)
        if isinstance(value, wp.array):
            found[f"{path}{name}"] = value
        elif type(value).__module__.startswith("hma.") or hasattr(value, "_cls"):
            found.update(arrays(value, f"{path}{name}.", seen))
    return found


class Machine:
    def __init__(self, hz, oil_hz=None, soil_hz=None, control_hz=None):
        self.hz = hz
        self.oil_every = hz // (oil_hz or hz)
        self.control_every = hz // (control_hz or oil_hz or hz)
        self.soil_every = hz // (soil_hz or hz)
        self.model = articulated_model(tracks=True, soil_dx=DX)
        self.model.opt.timestep = 1 / hz
        self.data = mj.MjData(self.model)
        mj.mj_resetDataKeyframe(self.model, self.data, 0)
        sync(self.model, self.data)
        soil = articulated_model(tracks=True, soil_dx=DX)
        soil.opt.timestep = self.soil_every / hz
        self.terrain = Terrain(soil, 1, DX, "cpu", SAND)
        self.terrain.reset()
        self.terrain._bucket = self._bucket
        self.clearance = Clearance(self.model)
        self.circuit = hydraulic.Circuit(self.model, self.data)
        self.circuit.dt = self.oil_every / hz
        self.parts = np.zeros((4, 6))
        self.wrench = np.zeros(6)

    def _bucket(self):
        t = self.terrain
        args = t.height, t.compaction, t.pose, t.velocity, t.wrench
        before = np.zeros(6)
        calls = (
            lambda: t.tool.cut(*args),
            lambda: t.shell.apply(*args),
            lambda: wp.launch(
                _resistance, 1, [t.wrench, t.tool.inventory, t.resistance], device=t.device
            ),
            lambda: t.payload.apply(
                t.pose, t.velocity, t.tool.inventory, t.wrench, flight=t.tool._flight
            ),
        )
        for i, call in enumerate(calls):
            call()
            after = t.wrench.numpy()[0, 1].astype(float)
            self.parts[i], before = after - before, after
        t.slopes.steel(t.height, t.pose, t.shell.points)

    def _soil(self, live):
        t, m, d = self.terrain, self.model, self.data
        t._pose_cpu(d)
        velocity, speed = t.velocity.numpy()[0], np.empty(6)
        for k, body in enumerate((t.base, t.bucket)):
            mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_XBODY, body, speed, 0)
            velocity[k] = speed
        t._v.numpy()[0] = d.qvel
        t._f.zero_()
        self.parts[:] = 0
        if live:
            t._contact(t._v, t._f)
            self.wrench = t.wrench.numpy()[0, 1].astype(float)
        else:
            t.tracks.apply(t.height, t.compaction, t.pose, t.velocity, t._v, t._f)
        self.track_force = t._f.numpy()[0].copy()

    def step(self, k, row, load=None):
        """One physics step. `load` replaces the soil's wrench on the bucket."""
        m, d, c = self.model, self.data, self.circuit
        mj.mj_step1(m, d)
        self.clearance.check(d)
        if k % self.soil_every == 0:
            self._soil(load is None)
        if load is not None:
            self.wrench = load
        d.qfrc_applied[:] = self.track_force
        body = self.terrain.bucket
        w = self.wrench
        mj.mj_applyFT(m, d, w[3:], w[:3], d.xpos[body], body, d.qfrc_applied)
        if k % self.control_every == 0:
            dt, c.dt = c.dt, self.control_every / self.hz
            self.effort = c.request(m, d, row[:4], *row[4:])
            c.dt = dt
        if k % self.oil_every == 0:
            c.apply(d, self.effort)
        mj.mj_step2(m, d)
        if (k + 1) % self.oil_every == 0:
            c.settle(d)

    def save(self, previous):
        c, d = self.circuit, self.data
        return {
            "state": [d.qpos.copy(), d.qvel.copy(), d.qacc_warmstart.copy(), d.ctrl.copy()],
            "time": d.time,
            "terrain": {k: a.numpy().copy() for k, a in arrays(self.terrain).items()},
            "circuit": [c.sample.copy(), c.position.copy(), c.compensation.copy(), c.brake.copy()],
            "previous": previous,
        }

    def _repack(self, saved, flight, slots):
        """Move soil in the air to the shorter list of a coarser rate, in the same order."""
        old, new = saved, arrays(self.terrain)
        live = np.flatnonzero(old[f"{flight}particles"][0, :, 3])
        cursor = old[f"{flight}cursor"][0]
        live = live[np.argsort((live - cursor) % old[f"{flight}particles"].shape[1])]
        to = STREAMS * np.arange(len(live)) + live % STREAMS
        for name in slots:
            values = new[name].numpy()
            values[:] = 0
            values[0, to] = old[name][0, live]
        new[f"{flight}cursor"].fill_(STREAMS * len(live))

    def load(self, s):
        c, d = self.circuit, self.data
        for a, b in zip((d.qpos, d.qvel, d.qacc_warmstart, d.ctrl), s["state"], strict=True):
            a[:] = b
        d.time = s["time"]
        mj.mj_forward(self.model, d)
        d.qacc_warmstart[:] = s["state"][2]
        resized = []
        for name, a in arrays(self.terrain).items():
            old = s["terrain"][name]
            if old.shape == a.numpy().shape:
                a.assign(old)
            else:
                resized.append(name)
        flight = "tool._flight."
        slots = [f"{flight}{k}" for k in ("particles", "velocity", "outward", "hits")]
        if set(resized) - {*slots, "tool.particles"}:
            raise RuntimeError(f"Cannot carry over {resized}")
        if resized:
            self._repack(s["terrain"], flight, slots[:3])
        c.sample, c.position, c.compensation, c.brake = (a.copy() for a in s["circuit"])
        stride = round(self.control_every / self.hz * FINE)
        c._previous = tuple(a.copy() for a in s["previous"][-stride])


def lead(hz):
    """The coupled dig from the start to the end of Cut 1."""
    m = Machine(hz)
    sub, frames, previous = hz // FPS, [], []
    for row in COMMANDS[:START]:
        for k in range(sub):
            m.step(k, row)
            previous = [*previous[-7:], m.circuit._previous]
        frames.append(np.r_[m.data.qpos, m.data.qvel])
    return m, np.array(frames), m.save(previous)


def run(state, hz, trace=None, **rates):
    """Follow the curl. A trace has one wrench per physics step."""
    m = Machine(hz, **rates)
    m.load(state)
    sub = hz // FPS
    out = {k: [] for k in ("q", "v", "lip", "held", "wrench", "parts", "axis", "oil", "track")}
    hinge = m.model.joint("bucket").id
    lip = m.model.site("bucket_tip").id
    i = 0
    for row in COMMANDS[START:END]:
        for k in range(sub):
            m.step(k, row, None if trace is None else trace[i])
            i += 1
            d, w = m.data, m.wrench
            arm = d.xpos[m.terrain.bucket] - d.xanchor[hinge]
            axis = d.xaxis[hinge]
            loads = np.vstack((w, m.parts))
            out["axis"].append((loads[:, :3] + np.cross(arm, loads[:, 3:])) @ axis)
            out["wrench"].append(w.copy())
            out["track"].append(m.track_force.copy())
            s = m.circuit.sample
            port = s["pressure"][3]
            out["oil"].append(
                [
                    *(float(s[k]) for k in ("limited", "shaft", "rail")),
                    *port,
                    *s["command"][3],
                    *s["flow"][3],
                ]
                + [d.ctrl[3], *m.circuit.compensation]
            )
        mj.mj_kinematics(m.model, m.data)
        out["q"].append(m.data.qpos.copy())
        out["v"].append(m.data.qvel.copy())
        out["lip"].append(m.data.site_xpos[lip].copy())
        out["held"].append(m.terrain.tool.inventory.numpy()[0, 1])
    return {k: np.array(v) for k, v in out.items()}


def resample(trace, source, hz, hold=False):
    if hz == source:
        return trace
    if hz > source:
        return trace.repeat(hz // source, axis=0)
    n = source // hz
    return trace[::n] if hold else trace.reshape(-1, n, 6).mean(axis=1)


def gap(a, b):
    """Case a against case b at the frame times. Angles in degrees, lengths in mm."""
    last = CURL - START
    joints = np.degrees(a["q"][:, 7:11] - b["q"][:, 7:11])
    peak = np.abs(joints[:, 3]).argmax()
    lip = 1000 * np.linalg.norm(a["lip"] - b["lip"], axis=1)
    impulse = [(x["axis"][: len(x["axis"]) * last // (END - START)]).mean(0) for x in (a, b)]
    return {
        "bucket_peak_deg": joints[peak, 3],
        "bucket_peak_frame": int(START + 1 + peak),
        "bucket_curl_end_deg": joints[last - 1, 3],
        "other_joints_max_deg": np.abs(joints[:, :3]).max(),
        "lip_max_mm": lip.max(),
        "lip_curl_end_mm": lip[last - 1],
        "base_max_mm": 1000 * np.linalg.norm(a["q"][:, :3] - b["q"][:, :3], axis=1).max(),
        "mean_hinge_moment_nm": dict(zip(("total", *PARTS), impulse[0] - impulse[1], strict=True)),
        "held_curl_end_kg": a["held"][last - 1] - b["held"][last - 1],
    }


def archive_check(path, frames):
    with np.load(path, allow_pickle=False) as a:
        old = a["frames"][1 : len(frames) + 1, : frames.shape[1]]
    return {
        "identical": bool(np.array_equal(old, frames)),
        "max": float(np.abs(old - frames).max()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="256 Hz CPU recording of the same dig")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    git = ["git", "-C", str(Path(__file__).parent)]
    report = {
        "revision": subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip(),
        "changed": subprocess.check_output([*git, "status", "--porcelain"], text=True).split("\n"),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "archive_sha256": hashlib.sha256(args.archive.read_bytes()).hexdigest(),
        "versions": {"warp": wp.config.version, "mujoco": mj.__version__, "numpy": np.__version__},
    }
    began = time.perf_counter()
    cases = {}

    def add(name, *a, **k):
        cases[name] = run(*a, **k)
        np.savez_compressed(args.out / f"{name}.npz", **cases[name])
        print(f"{time.perf_counter() - began:6.1f} s  {name}", flush=True)
        return cases[name]

    coarse, frames, own = lead(256)
    report["archive_256"] = archive_check(args.archive, frames)
    fine, fine_frames, start = lead(FINE)
    report["lead_gap_deg"] = np.degrees(frames[-1, 7:11] - fine_frames[-1, 7:11]).tolist()
    report["start"] = {
        "airborne_packets": int(start["terrain"]["tool._flight.live"][0]),
        "held_kg": [float(s["terrain"]["tool.inventory"][0, 1]) for s in (own, start)],
    }
    print(json.dumps(report, indent=1), flush=True)

    natural = {}
    for m in (coarse, fine):
        states = []
        for row in COMMANDS[START:END]:
            for k in range(m.hz // FPS):
                m.step(k, row)
            states.append(np.r_[m.data.qpos, m.data.qvel])
        states, nq = np.array(states), m.model.nq
        natural[m.hz] = {"q": states[:, :nq], "v": states[:, nq:]}
        if m is coarse:
            frames = np.vstack((frames, states))
    report["archive_256_to_end"] = archive_check(args.archive, frames)
    lag = np.degrees(natural[256]["q"][:, 10] - natural[FINE]["q"][:, 10])
    report["whole_dig_lag_deg"] = {
        "peak": lag[np.abs(lag).argmax()],
        "peak_frame": int(START + 1 + np.abs(lag).argmax()),
        "curl_end": lag[CURL - START - 1],
    }
    loads = {}
    for hz in (FINE, 512, 256):
        loads[hz] = add(f"coupled-{hz}", start, hz)["wrench"]
    same = lambda a, b: {  # noqa: E731
        "identical": all(np.array_equal(a[k], b[k]) for k in ("q", "v")),
        "bucket_max_deg": float(np.degrees(np.abs(np.subtract(a["q"], b["q"])[:, 10]).max())),
        "state_max": float(np.abs(np.subtract(a["q"], b["q"])).max()),
    }
    report["restart_1024"] = same(cases["coupled-1024"], natural[FINE])
    report["same_rate_replay"] = {
        hz: same(add(f"replay-{hz}", start, hz, loads[hz]), cases[f"coupled-{hz}"])
        for hz in (FINE, 512, 256)
    }
    print(json.dumps(report["same_rate_replay"], indent=1), flush=True)
    for hz in (512, 256):
        add(f"load1024-at-{hz}", start, hz, resample(loads[FINE], FINE, hz))
    add("load1024-held-at-256", start, 256, resample(loads[FINE], FINE, 256, hold=True))
    add("load256-at-1024", start, FINE, resample(loads[256], 256, FINE))
    stepped = resample(resample(loads[FINE], FINE, 256), 256, FINE)
    add("stepped", start, FINE, stepped)
    add("stepped-control256", start, FINE, stepped, control_hz=256)
    add("stepped-oil256", start, FINE, stepped, oil_hz=256)
    add("soil256-machine1024", start, FINE, soil_hz=256)
    none = np.zeros_like(loads[FINE])
    add("none-1024", start, FINE, none)
    add("none-256", start, 256, none[::4])

    pairs = {
        "coupled 256": ("coupled-256", "coupled-1024"),
        "coupled 512": ("coupled-512", "coupled-1024"),
        "no soil 256": ("none-256", "none-1024"),
        "1024 load, 256 machine": ("load1024-at-256", "replay-1024"),
        "1024 load, 512 machine": ("load1024-at-512", "replay-1024"),
        "1024 load sampled, 256 machine": ("load1024-held-at-256", "replay-1024"),
        "256 load, 1024 machine": ("load256-at-1024", "replay-1024"),
        "256 load, both machines": ("replay-256", "load256-at-1024"),
        "force steps alone": ("stepped", "replay-1024"),
        "controller at 256": ("stepped-control256", "stepped"),
        "chambers at 256": ("stepped-oil256", "stepped-control256"),
        "rigid body at 256": ("load1024-at-256", "stepped-oil256"),
        "soil at 256, 1024 machine": ("soil256-machine1024", "coupled-1024"),
        "machine at 256 under 256 soil": ("coupled-256", "soil256-machine1024"),
    }
    report["gaps"] = {k: gap(cases[a], cases[b]) for k, (a, b) in pairs.items()}
    report["limited_share"] = {k: float(c["oil"][:, 0].mean()) for k, c in cases.items()}
    report["seconds"] = time.perf_counter() - began
    text = json.dumps(report, indent=1, allow_nan=False)
    (args.out / "report.json").write_text(text)
    for k, g in report["gaps"].items():
        m = g["mean_hinge_moment_nm"]["total"]
        print(
            f"{k:32s} bucket {g['bucket_peak_deg']:+7.3f} at {g['bucket_peak_frame']}, "
            f"end {g['bucket_curl_end_deg']:+7.3f}, others {g['other_joints_max_deg']:.3f} deg, "
            f"lip {g['lip_max_mm']:6.2f} mm, moment {m:+8.1f} N m"
        )


if __name__ == "__main__":
    main()
