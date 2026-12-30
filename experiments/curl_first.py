"""Where a coarse machine first leaves a fine one, from the same state under the same soil impulse.

    python curl_first.py STATE.pkl OUT.json --hz 256 --steps 4

Runs one saved state of curl_causes.py at the coarse rate and at 1,024 Hz and compares them after
each coarse step. Torques are means over the coarse step, so torque times its length is an impulse.
"""

import argparse
import json
import pickle
from pathlib import Path

import curl_causes as causes
import curl_timestep as probe
import numpy as np

FINE = probe.FINE
NAMES = "speed_mrad_s", "torque_nm", "estimate_nm", "command_kpa", "oil_ml", "pressure_kpa"


def follow(state, load, hz, coarse, steps, **options):
    m = causes.Machine(hz, **options)
    m.load(state)
    per, each, rows = hz // coarse, FINE // hz, []
    row = probe.COMMANDS[probe.START]
    for i in range(steps):
        torque, flow = [], []
        for k in range(per):
            n = i * per + k
            m.step(n, row, load[n * each : (n + 1) * each].mean(axis=0))
            s = m.circuit.sample
            torque.append(m.data.ctrl[3])
            flow.append((s["flow"][3] - s["bypass"][3] - s["return_flow"][3]) / hz)
        s = m.circuit.sample
        rows.append(
            [
                1e3 * m.data.qvel[9],
                np.mean(torque),
                m.circuit.compensation[3],
                *(s["command"][3] / 1e3),
                *(1e6 * np.sum(flow, axis=0)),
                *(s["pressure"][3] / 1e3),
            ]
        )
    return np.array(rows, dtype=float)


def main(args):
    saved = pickle.loads(args.state.read_bytes())
    causes.configure(saved["settings"])
    state, load = saved["state"], saved["coupled"]["wrench"]
    run = lambda hz, **k: follow(state, load, hz, args.hz, args.steps, **k)  # noqa: E731
    fine = run(FINE)
    if not np.array_equal(fine, run(FINE)):
        raise RuntimeError("the fine machine does not repeat itself")
    cases = {"1024": fine}
    for name in ("", "exact", "ahead", "both"):
        options = {k: True for k in ("exact", "ahead") if name in (k, "both")}
        cases[f"{args.hz} {name}".strip()] = run(args.hz, **options)
    columns = "speed", "torque", "estimate", "cmd a", "cmd b", "oil a", "oil b", "port a", "port b"
    print(" " * 14, *(f"{c:>9s}" for c in columns))
    for name, rows in cases.items():
        for i, r in enumerate(rows if name == "1024" else rows - fine):
            print(f"{name:10s} {i + 1:3d}", *(f"{x:9.2f}" for x in r))
    text = {
        **causes.identity(),
        "columns": NAMES,
        "rows": {k: v.tolist() for k, v in cases.items()},
    }
    args.out.write_text(json.dumps(text, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--hz", type=int, default=256)
    parser.add_argument("--steps", type=int, default=4)
    main(parser.parse_args())
