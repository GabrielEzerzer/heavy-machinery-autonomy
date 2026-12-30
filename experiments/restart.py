"""Dig a saved job again with its commands held for 40 frames, then check the cuts, whole and damaged.

    python restart.py OUT.json SOURCE.npz DEVICE HOLD[,HOLD...]

A hold of -1 is the dig without one. Marks are cuts the lip path cannot explain. The four damaged copies change
only what was recorded, in the first frames with pickup after the hold (or, for `parked`, during it), and each
must be marked in the frame that was damaged:

    lifted  the lip 60 mm higher            beside  the pickup three cells to the side
    parked  150 g picked up by a still lip  extra   the pickup of a frame plus 5 kg
"""

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from hma.world import verify as V
from hma.world.dig import Dig
from hma.world.trials import Trials, _read_inputs

LIPS = V._lips


def marks(w, lift=(), height=0.06):
    def lips(w, before=0):
        return [
            (tip + [0, 0, height * (i in lift)], across)
            for i, (tip, across) in enumerate(LIPS(w, before))
        ]

    V._lips = lips
    try:
        return [i for i, good in enumerate(V._standing_cuts(w)) if not good]
    finally:
        V._lips = LIPS


def copy(w, **changes):
    return SimpleNamespace(
        **{
            **vars(w),
            "_stages": w._stages,
            "hz": w.hz,
            "height": w.height,
            "soil": w.soil,
            **changes,
        }
    )


def damaged(w, hold):
    o, n, cells, kg = w._cut_offsets, len(w.height), w._cut_cells, w._cut_kg
    first = next(i for i in range(hold + 40, len(o) - 1) if kg[o[i] : o[i + 1]].sum() > 0.2)
    part = slice(o[first], o[first + 1])
    out = {
        "lifted": (
            first,
            first
            in marks(
                w,
                lift=range(first - 3, len(o)),
            ),
        )
    }
    moved = cells.copy()
    moved[part] += 3
    out["beside"] = first, first in marks(copy(w, _cut_cells=moved))
    more = kg.copy()
    more[part.start] += 5
    out["extra"] = first, first in marks(copy(w, _cut_kg=more))
    still, tip = hold + 30, list(LIPS(w))[hold + 30][0]
    row, column = np.floor(tip[:2] / w._dx + n / 2).astype(int)
    at, end = o[still], o[still + 1]
    if row * n + column in cells[at:end]:
        out["parked"] = still, None
    else:
        k = at + np.searchsorted(cells[at:end], row * n + column)
        offsets = o.copy()
        offsets[still + 1 :] += 1
        out["parked"] = (
            still,
            still
            in marks(
                copy(
                    w,
                    _cut_offsets=offsets,
                    _cut_cells=np.insert(cells, k, row * n + column),
                    _cut_kg=np.insert(kg, k, 0.15),
                )
            ),
        )
    return {name: dict(frame=int(frame), caught=caught) for name, (frame, caught) in out.items()}


def main(out, source, device, holds):
    out, rows = Path(out), []
    if out.exists():
        raise ValueError("choose a new output")
    config = json.loads(np.load(source)["config"].item())
    jobs, issued = _read_inputs(source).inputs[1], np.load(source)["issued"][:, 0]
    for hold in map(int, holds.split(",")):
        began = time.time()
        held = (
            issued
            if hold < 0
            else np.r_[issued[:hold], np.repeat(issued[hold - 1 : hold], 40, 0), issued[hold:]]
        )
        t = Trials(
            1,
            device=device,
            dx=config.get("dx", 0.1),
            hz=config.get("hz", 256),
            material=jobs[0].material,
            horizon=len(held) + 2,
        )
        t.reset(jobs, record=True)
        for row in held:
            t.step(row[None])
        t.finish()
        path = out.with_name(f"{out.stem}-{hold}.npz")
        t.save_inputs(path)
        w = Dig(replay=path)
        rows.append(
            dict(
                hold=hold,
                marks=marks(w),
                damaged=damaged(w, hold) if hold > 0 else None,
                cut_kg=float(w._cut_kg.sum()),
                seconds=round(time.time() - began),
            )
        )
        print(json.dumps(rows[-1]), flush=True)
    out.write_text(
        json.dumps(dict(device=device, source=str(source), rows=rows), indent=1), encoding="utf-8"
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
