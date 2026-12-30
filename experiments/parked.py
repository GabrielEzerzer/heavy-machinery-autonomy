"""Add a false pickup under the resting lip of saved held digs and check that the replay marks it.

    python parked.py OUT.json RECORDING.npz:HOLD ...

Commands were held for 40 frames from HOLD. Every held frame without pickup gets its own copy with 150 g picked up
in the cell under the lip, and must be marked. Frames with real pickup are listed and left alone. `slowest` is the
control: the frame without pickup in which the lip moved least. The whole recording must have no marks of its own.
"""

import json
import sys
from pathlib import Path

import numpy as np
from restart import LIPS, copy, marks

from hma.world.dig import Dig


def check(path, hold):
    w = Dig(replay=path)
    o, cells, kg, n = w._cut_offsets, w._cut_cells, w._cut_kg, len(w.height)
    tips = np.array([tip for tip, _ in LIPS(w)])
    rows = []
    for i in range(hold + 1, hold + 40):
        moved, at, end = 1e3 * np.linalg.norm(tips[i] - tips[i - 1]), o[i], o[i + 1]
        row = dict(frame=i, lip_moved_mm=round(moved, 3), pickup_kg=round(float(kg[at:end].sum()), 5))
        if at == end:
            row_, column = np.floor(tips[i][:2] / w._dx + n / 2).astype(int)
            offsets = o.copy()
            offsets[i + 1 :] += 1
            false = copy(
                w,
                _cut_offsets=offsets,
                _cut_cells=np.insert(cells, at, row_ * n + column),
                _cut_kg=np.insert(kg, at, 0.15),
            )
            row["marked"] = i in marks(false)
        rows.append(row)
    free = [r for r in rows if "marked" in r]
    return dict(
        recording=str(path),
        hold=hold,
        own_marks=marks(w),
        slowest=min(free, key=lambda r: r["lip_moved_mm"]) if free else None,
        tested=len(free),
        missed=[r for r in free if not r["marked"]],
        frames=rows,
    )


def main(out, *jobs):
    out = Path(out)
    if out.exists():
        raise ValueError("choose a new output")
    done = []
    for job in jobs:
        path, hold = job.rsplit(":", 1)
        done.append(check(path, int(hold)))
        print(json.dumps({k: v for k, v in done[-1].items() if k != "frames"}), flush=True)
    out.write_text(json.dumps(done, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
