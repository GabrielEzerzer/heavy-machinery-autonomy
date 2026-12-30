"""The public dig with its own soil at one setting, on whichever source PYTHONPATH names.

    python whole_dig.py run OUT.npz --hz 256 --dx 0.1 --end 1300 [--late-filter] [--late-oil]
    python whole_dig.py compare REFERENCE.npz CASE.npz ...

`--late-filter` and `--late-oil` put one old term back into the corrected source.
"""

import argparse
from pathlib import Path

import curl_timestep as probe
import mujoco as mj
import numpy as np

import hma
from hma.world import hydraulic

CURLS = {"first curl": (304, 352), "second curl": (1160, 1208)}


def run(args):
    probe.DX = args.dx
    if args.late_filter:
        hydraulic.LOAD_FILTER = 1 / args.hz / np.log1p(1 / args.hz / hydraulic.LOAD_FILTER)
    m = probe.Machine(args.hz)
    lip, rows, worst = m.model.site("bucket_tip").id, [], [0.0, 0.0]
    for row in probe.COMMANDS[: args.end]:
        for k in range(args.hz // probe.FPS):
            if args.late_oil:
                m.circuit._speed = None
            m.step(k, row)
            s = m.circuit.sample
            worst[0] = max(worst[0], abs(float(s["residual"])))
            worst[1] += float(m.circuit.lag[0])
        mj.mj_kinematics(m.model, m.data)
        cut, held = m.terrain.tool.inventory.numpy()[0, :2]
        rows.append(np.r_[m.data.qpos[7:11], m.data.site_xpos[lip], cut, held])
    np.savez(args.out, rows=np.array(rows), worst=worst, source=str(hma.__file__))
    print(f"{args.out.stem}: oil residual {worst[0]:.3g} J, summed lag {worst[1]:.3g} J")


def compare(args):
    base = np.load(args.reference)["rows"]
    for path in args.cases:
        rows = np.load(path)["rows"]
        n = min(len(rows), len(base))
        gap = rows[:n] - base[:n]
        for name, (a, b) in {"whole dig": (0, n), **CURLS}.items():
            if b > n:
                continue
            g = gap[a:b]
            joint = np.degrees(g[:, :4])
            peak = np.abs(joint[:, 3]).argmax()
            print(
                f"{path.stem:12s} {name:12s} bucket {joint[peak, 3]:+7.3f} deg "
                f"at {a + peak + 1:4d}, others {np.abs(joint[:, :3]).max():6.3f} deg, "
                f"lip {1000 * np.linalg.norm(g[:, 4:7], axis=1).max():7.2f} mm, "
                f"cut {g[-1, 7]:+7.2f} of {base[b - 1, 7]:7.1f} kg, held {g[-1, 8]:+7.2f} kg"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    one = commands.add_parser("run")
    one.add_argument("out", type=Path)
    one.add_argument("--hz", type=int, default=256)
    one.add_argument("--dx", type=float, default=0.1)
    one.add_argument("--end", type=int, default=1300)
    one.add_argument("--late-filter", action="store_true")
    one.add_argument("--late-oil", action="store_true")
    one.set_defaults(call=run)
    two = commands.add_parser("compare")
    two.add_argument("reference", type=Path)
    two.add_argument("cases", type=Path, nargs="+")
    two.set_defaults(call=compare)
    chosen = parser.parse_args()
    chosen.call(chosen)
