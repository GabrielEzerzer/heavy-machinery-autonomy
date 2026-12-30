"""Which discrete terms of the machine model make a loaded bucket depend on the timestep.

    python curl_causes.py lead STATE.pkl --dx 0.1 --start 304 --end 352 --curl 344
    python curl_causes.py swap STATE.pkl OUT

`lead` digs at 1,024 Hz to one saved state and records the soil's load on the bucket from there.
`swap` imposes that load, averaged over each step, and changes one discrete term at a time.
Two terms are tested, each both ways: removed at a coarse rate, and added at the fine rate.

late filter   The load estimate reads a mean over the last step but is used as a value at its end,
              and its backward Euler gain leaves that half step in. `exact` uses 1 - exp(-dt / T).
late oil      Oil is metered for the speed at the start of a step, so a cylinder that speeds up is
              always short of it. `ahead` meters for the speed the last change points to.
"""

import argparse
import hashlib
import json
import pickle
import subprocess
import time
from pathlib import Path

import curl_timestep as probe
import mujoco as mj
import numpy as np
import warp as wp

from hma.world import hydraulic, transmission

FINE = probe.FINE
RATES = transmission.rates


class Machine(probe.Machine):
    """`exact` and `ahead` remove a term. `filter_late` and `oil_late` add it, in seconds."""

    def __init__(self, hz, exact=False, ahead=False, filter_late=0.0, oil_late=0.0, **rates):
        super().__init__(hz, **rates)
        self.exact, self.ahead = exact, ahead
        self.filter_late, self.oil_late = filter_late, round(oil_late * hz)
        self.speeds = []
        circuit, apply, settle = self.circuit, self.circuit.apply, self.circuit.settle
        observe = circuit._observe
        tau = hydraulic.LOAD_FILTER

        def observed(model, data):
            dt = circuit.dt
            wanted = tau + filter_late
            if exact:
                wanted = dt / -np.expm1(-dt / tau) - dt
            hydraulic.LOAD_FILTER = wanted
            try:
                observe(model, data)
            finally:
                hydraulic.LOAD_FILTER = tau

        def shifted(call, *args):
            transmission.rates = lambda v: RATES(v) + self.shift
            try:
                return call(*args)
            finally:
                transmission.rates = RATES

        def applied(data, effort):
            now = RATES(data.qvel)
            self.speeds = [*self.speeds, now][-9:]
            self.shift = np.zeros(6)
            if ahead and len(self.speeds) > 1:
                self.shift = now - self.speeds[-2]
            if self.oil_late and len(self.speeds) > self.oil_late:
                self.shift = self.speeds[-1 - self.oil_late] - now
            shifted(apply, data, effort)

        circuit._observe = observed
        circuit.apply = applied
        circuit.settle = lambda data: shifted(settle, data)

    def load(self, state):
        super().load(state)
        stride = FINE // self.hz if self.hz < FINE else 1
        past = [np.r_[a[0], 0, 0] for a in state["previous"][-1::-stride]][::-1]
        belts = RATES(self.data.qvel)[4:]
        self.speeds = [np.r_[a[:4], belts] for a in past]


def configure(settings):
    probe.DX = settings["dx"]
    probe.START, probe.CURL, probe.END = (settings[k] for k in ("start", "curl", "end"))


def identity():
    git = ["git", "-C", str(Path(__file__).parent)]
    files = [Path(__file__), Path(probe.__file__)]
    return {
        "revision": subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip(),
        "changed": subprocess.check_output([*git, "status", "--porcelain"], text=True).split("\n"),
        "scripts": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        "versions": {"warp": wp.config.version, "mujoco": mj.__version__, "numpy": np.__version__},
    }


def lead(args):
    settings = {k: getattr(args, k) for k in ("dx", "start", "curl", "end")}
    configure(settings)
    began = time.perf_counter()
    _, _, state = probe.lead(FINE)
    print(f"{time.perf_counter() - began:.1f} s lead", flush=True)
    probe.Machine = Machine
    coupled = probe.run(state, FINE)
    print(f"{time.perf_counter() - began:.1f} s coupled", flush=True)
    result = {"settings": settings, "identity": identity(), "state": state, "coupled": coupled}
    args.state.write_bytes(pickle.dumps(result))


def swap(args):
    saved = pickle.loads(args.state.read_bytes())
    configure(saved["settings"])
    probe.Machine = Machine
    args.out.mkdir(parents=True)
    state, coupled = saved["state"], saved["coupled"]
    load, began = coupled["wrench"], time.perf_counter()
    half = lambda hz: 0.5 / hz - 0.5 / FINE  # noqa: E731
    whole = lambda hz: 1 / hz - 1 / FINE  # noqa: E731
    cases = {"1024": (FINE, {})}
    for hz in (256, 512):
        cases[f"{hz}"] = (hz, {})
        cases[f"{hz} exact"] = (hz, {"exact": True})
        cases[f"{hz} ahead"] = (hz, {"ahead": True})
        cases[f"{hz} both"] = (hz, {"exact": True, "ahead": True})
        cases[f"1024 filter as {hz}"] = (FINE, {"filter_late": half(hz)})
        cases[f"1024 oil as {hz}"] = (FINE, {"oil_late": whole(hz)})
        cases[f"1024 both as {hz}"] = (FINE, {"filter_late": half(hz), "oil_late": whole(hz)})
    cases["1024 both"] = (FINE, {"exact": True, "ahead": True})
    done, report = {}, {"state": saved["identity"], **identity(), "settings": saved["settings"]}
    for name, (hz, options) in cases.items():
        probe.Machine = lambda rate, options=options, **k: Machine(rate, **options, **k)
        done[name] = probe.run(state, hz, probe.resample(load, FINE, hz))
        print(f"{time.perf_counter() - began:6.1f} s  {name}", flush=True)
        np.savez_compressed(args.out / f"{name.replace(' ', '-')}.npz", **done[name])
    report["self_replay"] = {
        k: bool(np.array_equal(done["1024"][k], coupled[k])) for k in ("q", "v", "lip", "oil")
    }
    report["gaps"] = {}
    for base in ("1024", "1024 both"):
        for name, case in done.items():
            report["gaps"][f"{name} against {base}"] = g = probe.gap(case, done[base])
            print(
                f"{name:22s} against {base:9s} peak {g['bucket_peak_deg']:+7.3f} at "
                f"{g['bucket_peak_frame']}, end {g['bucket_curl_end_deg']:+7.3f}, "
                f"others {g['other_joints_max_deg']:.3f} deg, lip {g['lip_max_mm']:6.2f} mm"
            )
    print(report["self_replay"])
    (args.out / "report.json").write_text(json.dumps(report, indent=1, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    one = commands.add_parser("lead")
    one.add_argument("state", type=Path)
    one.add_argument("--dx", type=float, default=0.1)
    one.add_argument("--start", type=int, default=304)
    one.add_argument("--curl", type=int, default=344)
    one.add_argument("--end", type=int, default=352)
    one.set_defaults(call=lead)
    two = commands.add_parser("swap")
    two.add_argument("state", type=Path)
    two.add_argument("out", type=Path)
    two.set_defaults(call=swap)
    chosen = parser.parse_args()
    chosen.call(chosen)
