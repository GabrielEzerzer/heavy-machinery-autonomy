"""Abrupt commands and loads on a bare machine, to look for a circuit that rings or runs away.

    python harsh.py OUT.json [--late-filter] [--late-oil]

No soil. Each case runs at 256 and 1,024 Hz from the start pose:
    reverse     arm and bucket targets jump between two ends every 0.25 s
    all         swing, boom, arm, bucket and both belts reverse together every 0.25 s
    curl        a curl against a hinge load that rises to 30 kN m in 0.5 s and vanishes at 0.8 s
    stall       a curl against a load that rises to 100 kN m, more than the cylinder can give
    chatter     a 20 kN m bucket load that switches on and off every 1/64 s
    relief      boom valve open at relief pressure, under a load swinging 20% either side of the
                most it can hold, 8 times a second
    hold        no motion asked, with a full bucket hung on at once
`ring` is the share of bucket speed changes that undo the step before, by more than 1 mrad/s, after
the first 0.1 s. A circuit ringing at its own timestep gives nearly 1.
"""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from hma.world import hydraulic, transmission
from hma.world.articulation import articulated_model
from hma.world.balance import PAYLOAD_CENTRE

SECONDS = 1.5
CASES = "reverse", "all", "curl", "stall", "chatter", "relief", "hold"


def case(name, hz, late_oil):
    m = articulated_model(tracks=True)
    m.opt.timestep = 1 / hz
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, 0)
    mj.mj_forward(m, d)
    c = hydraulic.Circuit(m, d)
    home, bucket, out = d.qpos[7:11].copy(), d.body("bucket"), []
    speed, angle, port = [], [], []
    for k in range(round(SECONDS * hz)):
        t = k / hz
        mj.mj_step1(m, d)
        side = 1 if int(t * 4) % 2 else -1
        target, belts, load = home.copy(), (0.0, 0.0), 0.0
        if name in ("reverse", "all"):
            target[2:] += side * np.array([0.5, 0.8])
        if name == "all":
            target[:2] += side * np.array([0.5, 0.2])
            belts = 0.5 * side, 0.5 * side
        if name in ("curl", "stall"):
            target[3] += 1.0
            load = 30e3 * min(t / 0.5, 1) * (t < 0.8) if name == "curl" else 100e3 * min(t, 1)
        if name == "chatter":
            target[3] += 1.0
            load = 20e3 * (int(t * 64) % 2)
        d.qfrc_applied[:] = 0
        if name == "hold":
            point = bucket.xpos + bucket.xmat.reshape(3, 3) @ PAYLOAD_CENTRE
            weight = np.array([0, 0, -720 * 9.81])
            mj.mj_applyFT(m, d, weight, np.zeros(3), point, bucket.id, d.qfrc_applied)
        d.qfrc_applied[9] -= load
        if late_oil:
            c._speed = None
        effort, command = c.request(m, d, target, *belts), None
        if name == "relief":
            lever = transmission.lever(d.qpos)
            command, lift = transmission.targets(lever, effort), lever[1].argmin()
            command[1] = transmission.LIMIT[1] * (np.arange(2) == lift)
            most = lever[1, lift] * transmission.LIMIT[1, 0]
            d.qfrc_applied[7] = d.qfrc_bias[7] - most * (1 + 0.2 * np.sin(16 * np.pi * t))
        c.apply(d, effort, command=command)
        mj.mj_step2(m, d)
        c.settle(d)
        s = c.sample
        speed.append(d.qvel[6:10].copy())
        angle.append(d.qpos[7:11].copy())
        port.append(s["pressure"].copy())
        row = s["residual"], c.lag[0], s["shaft"] / hz, np.sum(s["relief"]) / hz
        out.append([float(x) for x in row])
    speed, angle, out, port = (np.array(a) for a in (speed, angle, out, port))
    late = np.diff(speed[hz // 10 :, 3])
    undone = (late[1:] * late[:-1] < 0) & (np.minimum(abs(late[1:]), abs(late[:-1])) > 1e-3)
    return angle[hz // 256 - 1 :: hz // 256], {
        "finite": bool(np.isfinite(angle).all()),
        "ring": float(undone.mean()),
        "peak_speed": float(np.abs(speed).max()),
        "peak_port_mpa": float(port.max() / 1e6),
        "residual_max_j": float(np.abs(out[:, 0]).max()),
        "lag_sum_j": float(out[:, 1].sum()),
        "relief_l": float(1e3 * out[:, 3].sum()),
        "shaft_j": float(out[:, 2].sum()),
    }


def main(args):
    report, taken = {}, hydraulic.LOAD_FILTER
    for name in args.cases or CASES:
        paths = {}
        for hz in (256, 1024):
            hydraulic.LOAD_FILTER = taken
            if args.late_filter:
                hydraulic.LOAD_FILTER = 1 / hz / np.log1p(1 / hz / taken)
            paths[hz], report[f"{name} {hz}"] = case(name, hz, args.late_oil)
        gap = np.degrees(paths[256] - paths[1024])
        report[f"{name} 256"]["gap_deg"] = np.abs(gap).max(axis=0).tolist()
        for hz in (256, 1024):
            r = report[f"{name} {hz}"]
            print(
                f"{name:8s} {hz:5d} finite {r['finite']} ring {r['ring']:.3f} "
                f"speed {r['peak_speed']:6.2f} port {r['peak_port_mpa']:5.1f} MPa "
                f"residual {r['residual_max_j']:.1e} J lag {r['lag_sum_j']:+8.2f} "
                f"of {r['shaft_j']:8.0f} J relief {r['relief_l']:.3f} L",
                *(f"{x:.2f}" for x in r.get("gap_deg", ())),
            )
    args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cases", nargs="+", choices=CASES)
    parser.add_argument("--late-filter", action="store_true")
    parser.add_argument("--late-oil", action="store_true")
    main(parser.parse_args())
