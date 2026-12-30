"""Which step of the public dig leaves the most hydraulic energy unbalanced, and is it known?

    python step_energy.py run OUT.npz DEVICE DX HZ [RECORDING.npz]
    python step_energy.py worst RUN.npz ...

At every physics step this keeps the residual, the lag, the shaft power and the work. The monitor's
max_step_residual_fraction is the largest |residual| / (shaft dt). The live audit of a trial allows
|residual + lag| up to 0.02 shaft dt + 1e-6 J. With a recording, the poses must match it exactly.
"""

import json
import sys

import numpy as np

NAMES = "residual lag shaft work stored loss rail".split()


def run(out, device, dx, hz, recording=None):
    import warp as wp

    from hma.world import gpu_hydraulic as gpu
    from hma.world.dig import Dig
    from hma.world.recording import provenance

    w = Dig(device=device, dx=float(dx), hz=int(hz))
    many = int(hz) // 32 * len(w.commands)
    rows = np.zeros((many, len(NAMES)))
    observe = w.monitor.observe
    if w.batch is None:
        done = []

        def also():
            observe()
            s = w.circuit.sample
            rows[len(done)] = [w.circuit.lag[0] if n == "lag" else s[n].item() for n in NAMES]
            done.append(1)

    else:
        log = wp.zeros((many, len(NAMES)), dtype=wp.float64, device=w.batch.oil.device)
        count = wp.zeros(1, dtype=int, device=w.batch.oil.device)

        def also():
            observe()
            wp.launch(_keep, 1, [w.batch._samples, w.batch._lag, count, log])

        @wp.kernel
        def _keep(
            oil: wp.array[gpu.Sample],
            lag: wp.array[wp.float64],
            count: wp.array[int],
            log: wp.array2d[wp.float64],
        ):
            s, i = oil[0], count[0]
            log[i, 0] = s.residual
            log[i, 1] = lag[0]
            log[i, 2] = s.shaft
            log[i, 3] = s.work
            log[i, 4] = s.stored
            log[i, 5] = s.loss
            log[i, 6] = s.rail
            count[0] = i + 1

    w.monitor.observe = also
    poses = [np.r_[w.data.qpos, w.data.qvel]]
    while not w.finished:
        w.step()
        poses.append(np.r_[w.data.qpos, w.data.qvel])
    if w.batch is not None:
        rows, taken = log.numpy(), count.numpy()[0]
    else:
        taken = len(done)
    if taken != many:
        raise SystemExit(f"{taken} steps kept, {many} expected")
    summary = {k: v[0].item() for k, v in w.monitor.read().items()}
    poses = np.array(poses)
    if recording:
        a = np.load(recording, allow_pickle=False)["frames"]
        same = np.array_equal(a[:, : poses.shape[1]], poses.astype(a.dtype))
        print("poses match the recording", same)
        if not same:
            raise SystemExit(1)
    np.savez(
        out,
        rows=rows,
        poses=poses,
        hz=int(hz),
        dx=float(dx),
        source=json.dumps(provenance(device)),
        summary=json.dumps(summary),
    )
    worst([out])


def worst(paths):
    for path in paths:
        a = np.load(path)
        hz, summary = int(a["hz"]), json.loads(a["summary"].item())
        r = dict(zip(NAMES, a["rows"].T, strict=True))
        shaft = r["shaft"] / hz
        left = r["residual"] + r["lag"]
        raw = np.divide(abs(r["residual"]), shaft, where=shaft > 0, out=np.zeros_like(shaft))
        used = abs(left) / (0.02 * shaft + 1e-6)
        kept = summary["max_step_residual_fraction"]
        if not np.isclose(raw.max(), kept, rtol=1e-9):
            raise SystemExit(f"the log peaks at {raw.max()}, the monitor at {kept}")
        rows = []
        for name, i in (("raw peak", raw.argmax()), ("audit peak", used.argmax())):
            rows.append(
                f"  {name}: step {i} ({i / hz:.3f} s) residual {r['residual'][i]:+.4f} J, "
                f"lag {r['lag'][i]:+.4f} J, sum {left[i]:+.3e} J, shaft {shaft[i]:.3f} J, "
                f"raw {raw[i]:.4%}, audit uses {used[i]:.3%} of its allowance"
            )
        total = abs(summary["residual_j"]) / summary["shaft_j"]
        revision = json.loads(a["source"].item())["revision"][:7]
        print(f"{path} {revision} {float(a['dx']) * 1e3:.0f} mm {hz} Hz", *rows, sep="\n")
        print(f"  whole dig: residual {summary['residual_j']:+.2f} J, {total:.4%} of shaft input")


if __name__ == "__main__":
    run(*sys.argv[2:]) if sys.argv[1] == "run" else worst(sys.argv[2:])
