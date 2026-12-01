"""Ceiling check for the propping task: the scripted tracker told the drawn machine it drives, a
per-seed search over its own numbers, the front load after each landing, and per-decision traces.
Nothing here changes the baseline, the scene or the scorer."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from hma.hydraulics import NOMINAL, BaseController
from hma.hydraulics.circuit import (
    AREA,
    BYPASS_GAIN,
    DEMAND_MASK,
    JOINT_SIGN,
    OUTLET_DROP,
    PUMPS,
    REGENERATING,
    TABLES,
    TANK_PRESSURE,
    VALVE_DROP,
    full_speed,
)
from hma.hydraulics.controller import CONTROLLER_GAIN, CONTROLLER_RAMP, _wrap
from hma.hydraulics.params import CURVE_SEGMENTS
from hma.machine import JOINT_NAMES
from hma.train.evaluate import ROUNDS, _filler, episode_row
from hma.train.scene import CONTROL_HZ, PropScene, warm_compiled_step
from hma.train.task import PropPath, Settings, dev_seeds

DT = 0.005
WINDOW = 0.2
SEGMENT_POINTS = np.arange(CURVE_SEGMENTS + 1, dtype=float)


def informed_opening(q, speed, pressures, ramp, spool_flow) -> np.ndarray:
    speed = np.asarray(speed, float)
    pressures = np.asarray(pressures, float)
    joints = np.arange(len(JOINT_NAMES))
    extend = speed * JOINT_SIGN > 0
    d = np.where(extend, 0, 1)
    inlet = np.where(extend, 0, 1)
    share = np.where(speed == 0.0, 0.0, np.abs(speed) / full_speed(q, speed))
    p_in = pressures[joints, inlet]
    p_out = pressures[joints, 1 - inlet]
    drop = OUTLET_DROP[d, joints]
    outlet = spool_flow * (np.sqrt(np.maximum(p_out - TANK_PRESSURE, 0.0) / drop)
                           + REGENERATING[d, joints] * np.sqrt(np.maximum(p_out - p_in, 0.0)))
    overrun = (p_out > TANK_PRESSURE) & (
        p_out * AREA[joints, 1 - inlet] > p_in * AREA[joints, inlet])
    fed = (DEMAND_MASK[d, joints] > 0.0) & (share > 0.0)[:, None]
    pushed = fed & ~overrun[:, None]
    bypass = np.zeros(len(JOINT_NAMES))
    for pump in range(PUMPS):
        if not pushed[:, pump].any():
            continue
        owner = np.argmax(np.where(pushed[:, pump], share, -1.0))
        pressure = (np.max(np.where(fed[:, pump], p_in, TANK_PRESSURE))
                    + VALVE_DROP / spool_flow[owner] ** 2)
        bypass[owner] += BYPASS_GAIN * math.sqrt(max(pressure - TANK_PRESSURE, 0.0))
    bypass /= TABLES["demand"][d, joints].sum(-1)
    pushing = share + np.minimum(share / ramp, 1.0) * bypass * (1.0 - share) / (1.0 + bypass)
    braking = share / np.maximum(outlet, 1e-6)
    return np.minimum(np.where(overrun, braking, pushing), 1.0)


def command_for(area, machine, ramp: float) -> np.ndarray:
    area = np.clip(np.asarray(area, float), -1.0, 1.0)
    size = np.abs(area)
    command = np.zeros(len(JOINT_NAMES))
    for j in range(len(JOINT_NAMES)):
        target = min(size[j] / machine.gain[j], 1.0)
        travel = np.interp(target, machine.curve[j], SEGMENT_POINTS) / CURVE_SEGMENTS
        dead = machine.deadband[j] * min(size[j] / ramp, 1.0)
        command[j] = dead + (1.0 - machine.deadband[j]) * travel
    return np.sign(area) * np.minimum(command, 1.0)


class InformedController(BaseController):
    def __init__(self, path, control_hz: float, machine, gain: float = CONTROLLER_GAIN,
                 lead_scale: float = 1.0, ramp: float = CONTROLLER_RAMP,
                 through: bool = False):
        delay = np.round(machine.delay / DT) * DT
        super().__init__(path, control_hz, gain, float(np.mean(delay + machine.lag)), ramp)
        self.machine = machine
        self.leads = lead_scale * (delay + machine.lag)
        self.latency = round(machine.sensor_latency / DT) * DT
        self.through = through

    def _joints_at(self, times: np.ndarray) -> np.ndarray:
        return np.array([self.reference(float(t))[j] for j, t in enumerate(times)])

    def __call__(self, t: float, positions: np.ndarray, pressures: np.ndarray) -> np.ndarray:
        ahead = self._joints_at(t + self.leads)
        feedforward = _wrap(self._joints_at(t + self.leads + self.period) - ahead) / self.period
        positions = np.asarray(positions, float)
        pressures = np.asarray(pressures, float) - self.machine.pressure_offset
        error = _wrap(self.reference(t - self.latency) - positions)
        speed = self.gain * error
        if self.through:
            total = feedforward + speed
            opening = np.sign(total) * informed_opening(
                positions, total, pressures, self.ramp, self.machine.spool_flow)
            return command_for(opening, self.machine, self.ramp)
        feedback = speed / full_speed(positions, speed)
        opening = np.sign(feedforward) * informed_opening(
            positions, feedforward, pressures, self.ramp, self.machine.spool_flow)
        return command_for(opening + feedback, self.machine, self.ramp)


def knob_key(knobs) -> str:
    if knobs is None:
        return "baseline"
    return "g{:g}_l{:g}_r{:g}_t{:g}".format(*knobs[:4]) + ("" if knobs[4] else "_nominal")


class CeilingScene(PropScene):
    def __init__(self, n: int, rung: str, knobs: dict[int, tuple] | None = None,
                 trace: int | None = None):
        super().__init__(n, rung, "residual")
        self.knobs = knobs or {}
        self.trace_seed = trace
        self.trace_rows: list[dict] = []
        self.windows: list[dict] = []
        self._open = [[None, None] for _ in range(n)]
        self._clock = 0
        self._seen_front = np.zeros_like(self.front_prev)
        self._seen_speed = np.zeros_like(self.corner_prev)

    def _write(self, index: int, seed: int, task=None) -> None:
        super()._write(index, seed, task)
        knobs = self.knobs.get(seed)
        if knobs is not None:
            gain, lead_scale, ramp, through, told = knobs
            self.controllers[index] = InformedController(
                PropPath(self.tasks[index], self.pivot), CONTROL_HZ,
                self.machines[index] if told else NOMINAL,
                gain, lead_scale, ramp, bool(through))

    def _begin(self, index: int) -> None:
        self._open[index] = [None, None]

    def _prepare(self, times: np.ndarray, commands: np.ndarray) -> None:
        self._seen_front = self.front_prev.copy()
        self._seen_speed = self.corner_prev.copy()
        self._commands = commands

    def _close(self, index: int, track: int) -> None:
        window = self._open[index][track]
        self._open[index][track] = None
        rest = self.rest_load[index, track] / max(int(self.rest_count[index]), 1)
        self.windows.append({**window, "rest": float(rest),
                             "ratio": window["peak"] / rest if rest > 0 else float("nan")})

    def _watch(self, step: int, rot: np.ndarray, pitch: np.ndarray, roll: np.ndarray) -> None:
        self._clock += 1
        landed = self.front_prev & ~self._seen_front
        per = self._per_track
        for i in np.flatnonzero(landed.any(1) & self.touched):
            for track in range(2):
                hits = landed[i, track * per:(track + 1) * per]
                if not hits.any():
                    continue
                speed = float(self._seen_speed[i, track * per:(track + 1) * per][hits].max())
                window = self._open[i][track]
                if window is None:
                    self._open[i][track] = {
                        "seed": self.seeds[i], "track": track, "start": self._clock,
                        "time": float(self.k[i] * self.period + (step + 1) * self.dt),
                        "speed": speed, "peak": 0.0}
                else:
                    window["speed"] = max(window["speed"], speed)
        if any(w is not None for pair in self._open for w in pair):
            load = self._front_load()
            for i, pair in enumerate(self._open):
                for track, window in enumerate(pair):
                    if window is None:
                        continue
                    window["peak"] = max(window["peak"], float(load[i, track]))
                    if self._clock - window["start"] >= round(WINDOW / self.dt):
                        self._close(i, track)
        self._seen_front = self.front_prev.copy()
        self._seen_speed = self.corner_prev.copy()

    def step(self, actions: np.ndarray):
        obs, earned, terminated, infos = super().step(actions)
        for i in np.flatnonzero(terminated):
            for track in range(2):
                if self._open[i][track] is not None:
                    self._close(int(i), track)
        if self.trace_seed is not None and self.trace_seed in self.seeds:
            self._record(self.seeds.index(self.trace_seed))
        return obs, earned, terminated, infos

    def _record(self, i: int) -> None:
        if not self.active[i] and not self.done[i]:
            return
        t = self.k[i] * self.period
        ref, pitch = self.tilt(i)
        sensed = self.layer.observe()
        layer = self.layer
        load = self._front_load()[i]
        rest = self.rest_load[i] / max(int(self.rest_count[i]), 1)
        controller = self.controllers[i]
        joint_ref = controller.reference(t)
        q = self.data.qpos[layer._qpos[i]]
        row = {"t": t, "ref_tilt": math.degrees(ref), "tilt": math.degrees(pitch),
               "touched": bool(self.touched[i]), "bucket_on": bool(self.apart[i] == 0),
               "front_load_l": load[0], "front_load_r": load[1],
               "rest_l": rest[0], "rest_r": rest[1], "landing": float(self.landing[i]),
               "pump_flow_l_min": [float(x) * 60e3 for x in layer._pump[i]],
               "tip": [float(x) for x in self.data.site_xpos[self._tips[i]]]}
        for j, name in enumerate(JOINT_NAMES):
            row[f"cmd_{name}"] = float(self._commands[i, j])
            row[f"spool_{name}"] = float(layer._spool[i, j])
            row[f"ref_{name}"] = float(joint_ref[j])
            row[f"q_{name}"] = float(q[j])
            row[f"sensed_{name}"] = float(sensed.positions[i, j])
            row[f"p_{name}"] = [float(x) / 1e6 for x in layer._pressure[i, PUMPS + 2 * j:
                                                                     PUMPS + 2 * j + 2]]
        row["pump_p"] = [float(x) / 1e6 for x in layer._pressure[i, :PUMPS]]
        self.trace_rows.append(row)


def run_group(rung: str, seeds: list[int], knobs, machines: int = 8,
              trace: int | None = None) -> tuple[list[dict], list[dict], list[dict]]:
    assignment = {seed: knobs for seed in seeds} if knobs is not None else {}
    scene = CeilingScene(machines, rung, assignment, trace)
    pending, rows = dict(enumerate(seeds)), []
    label = knob_key(knobs)
    for round_ in range(ROUNDS):
        restarts = [0] * scene.n
        for slot in range(scene.n):
            scene.reset(slot, pending.get(slot, _filler(round_, slot, 0)))
        live = set(pending)
        while live:
            _, _, done, infos = scene.step(np.zeros((scene.n, scene.actions)))
            for slot in np.flatnonzero(done):
                slot = int(slot)
                if slot in live:
                    live.discard(slot)
                    if not infos[slot]["cut_short"]:
                        row = episode_row(scene, slot, infos[slot], label)
                        row["failed"] = "; ".join(scene.reasons(infos[slot]))
                        rows.append(row)
                        del pending[slot]
                restarts[slot] += 1
                scene.reset(slot, _filler(round_, slot, restarts[slot]))
        if not pending:
            scored = {r["seed"] for r in rows}
            windows = [{**w, "controller": label, "rung": rung} for w in scene.windows
                       if w["seed"] in scored]
            return rows, windows, scene.trace_rows
    raise RuntimeError(f"seeds {sorted(pending.values())} were cut short in {ROUNDS} rounds")


def run_many(jobs: list[tuple], procs: int) -> tuple[list[dict], list[dict]]:
    rows, windows = [], []
    if procs <= 1:
        results = [run_group(*job) for job in jobs]
    else:
        warm_compiled_step()
        with ProcessPoolExecutor(min(procs, len(jobs)), mp_context=get_context("spawn")) as pool:
            results = list(pool.map(run_group, *zip(*jobs, strict=True)))
    for r, w, _ in results:
        rows += r
        windows += w
    return rows, windows


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def groups(seeds: list[int], size: int = 8) -> list[list[int]]:
    return [seeds[k:k + size] for k in range(0, len(seeds), size)]


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def failures(row: dict) -> list[str]:
    info = {"cause": row["cause"] or None, "hold_share": float(row["hold_share"]),
            "landing": float(row["landing"]), "bucket_down": row["bucket_down"] == "True",
            "front_down": row["front_down"] == "True",
            "front_carried": float(row["front_carried"]),
            "front_speed": float(row["front_speed"])}
    return PropScene.reasons(SimpleNamespace(settings=Settings()), info)


def outcome_rank(row: dict) -> tuple:
    failed = failures(row)
    return (row["passed"] == "True", -len(failed), float(row["hold_share"]),
            -float(row["landing"]))


def best_per_seed(rows: list[dict]) -> dict[int, dict]:
    best: dict[int, dict] = {}
    for row in rows:
        seed = int(row["seed"])
        if seed not in best or outcome_rank(row) > outcome_rank(best[seed]):
            best[seed] = row
    return best


def summary(rows: list[dict]) -> list[str]:
    passed = sum(r["passed"] == "True" for r in rows)
    landing = np.array([float(r["landing"]) for r in rows])
    share = np.mean([float(r["hold_share"]) for r in rows])
    counts: dict[str, int] = {}
    for r in rows:
        if r["passed"] != "True":
            for reason in failures(r):
                counts[reason] = counts.get(reason, 0) + 1
    lines = [f"passes {passed} of {len(rows)}; landing median {np.median(landing):.3f} m/s, "
             f"90th percentile {np.quantile(landing, 0.9):.3f} m/s; hold share in band "
             f"{share:.2f}"]
    lines += [f"  {reason}: {count}" for reason, count in sorted(counts.items())]
    return lines


def load_bands(windows: list[dict]) -> list[str]:
    edges = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.6, math.inf]
    speed = np.array([float(w["speed"]) for w in windows])
    ratio = np.array([float(w["ratio"]) for w in windows])
    lines = ["| landing speed, m/s | windows | peak / resting front load: median | 90th pct | "
             "max |", "|---|---|---|---|---|"]
    for lo, hi in itertools.pairwise(edges):
        keep = (speed >= lo) & (speed < hi) & np.isfinite(ratio)
        if keep.any():
            r = ratio[keep]
            lines.append(f"| {lo:g} to {hi:g} | {keep.sum()} | {np.median(r):.2f} | "
                         f"{np.quantile(r, 0.9):.2f} | {r.max():.2f} |")
    return lines


def report(out: Path, rung: str, trained: Path | None) -> None:
    runs = sorted(path for path in out.glob(f"*_{rung}.csv")
                  if path.stem == f"baseline_{rung}" or path.stem.startswith("g"))
    sets = {path.stem[:-len(rung) - 1]: read_csv(path) for path in runs}
    told = [r for name, rows in sets.items() if name.startswith("g")
            and not name.endswith("_nominal") for r in rows]
    search_path = out / f"search_{rung}.csv"
    search = read_csv(search_path) if search_path.exists() else []
    best = best_per_seed(search + told)
    seeds = [int(r["seed"]) for r in sets["baseline"]]
    sets["tuned"] = [best[s] for s in seeds]
    if trained is not None:
        sets["trained"] = [r for r in read_csv(trained)
                           if r["controller"] == "policy" and int(r["seed"]) in set(seeds)]
    lines = [f"# Ceiling check, rung {rung}", ""]
    for name, rows in sets.items():
        lines += [f"## {name}", *summary(rows), ""]
    passed = {s: False for s in seeds}
    for rows in [*sets.values(), search]:
        for r in rows:
            passed[int(r["seed"])] |= r["passed"] == "True"
    never = [s for s in seeds if not passed[s]]
    lines += [f"## passed by nothing: {len(never)}", "", " ".join(map(str, never)), ""]
    windows = [w for path in out.glob(f"*_{rung}_landings.csv") for w in read_csv(path)]
    hardest: dict[tuple, dict] = {}
    for w in windows:
        key = (w["controller"], w["seed"], w["track"])
        if key not in hardest or float(w["speed"]) > float(hardest[key]["speed"]):
            hardest[key] = w
    lines += ["## front load after a landing, every run made here", "",
              "Every landing window:", "", *load_bands(windows), "",
              "The hardest landing of each track in each episode:", "",
              *load_bands(list(hardest.values())), ""]
    text = "\n".join(lines)
    (out / f"report_{rung}.md").write_text(text, encoding="utf-8")
    write_csv(sets["tuned"], out / f"tuned_{rung}.csv")
    print(text)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m hma.train.ceiling")
    parser.add_argument("what", choices=("score", "search", "trace", "report"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rung", required=True)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--procs", type=int, default=3)
    parser.add_argument("--knobs", type=json.loads, default=None)
    parser.add_argument("--grid", type=json.loads, default=None)
    parser.add_argument("--seeds", type=json.loads, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--trained", type=Path, default=None)
    args = parser.parse_args()
    seeds = args.seeds or dev_seeds(args.size)
    start = time.perf_counter()
    if args.what == "score":
        knobs = tuple(args.knobs) if args.knobs is not None else None
        rows, windows = run_many([(args.rung, g, knobs) for g in groups(seeds)], args.procs)
        name = f"{knob_key(knobs)}_{args.rung}"
        write_csv(rows, args.out / f"{name}.csv")
        write_csv(windows, args.out / f"{name}_landings.csv")
    elif args.what == "search":
        grids = args.grid if isinstance(args.grid[0][0], list) else [args.grid]
        points = [tuple(p) for grid in grids for p in itertools.product(*grid)]
        jobs = [(args.rung, g, p) for p in points for g in groups(seeds)]
        rows, windows = run_many(jobs, args.procs)
        write_csv(rows, args.out / f"search_{args.rung}.csv")
        write_csv(windows, args.out / f"search_{args.rung}_landings.csv")
    elif args.what == "report":
        report(args.out, args.rung, args.trained)
    else:
        everything = dev_seeds(args.size)
        k = everything.index(args.seed)
        group = everything[8 * (k // 8):8 * (k // 8) + 8]
        knobs = tuple(args.knobs) if args.knobs is not None else None
        rows, _, trace = run_group(args.rung, group, knobs, 8, args.seed)
        name = f"trace_{args.seed}_{knob_key(knobs)}_{args.rung}"
        write_csv(trace, args.out / f"{name}.csv")
        write_csv([r for r in rows if r["seed"] == args.seed], args.out / f"{name}_row.csv")
    print(f"{args.what} {args.rung} done in {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
