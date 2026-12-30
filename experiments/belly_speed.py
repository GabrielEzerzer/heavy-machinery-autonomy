"""Time a batch on the graphics card and fingerprint where its machines and soil end up.

    python belly_speed.py OUT.json WORLDS DX DECISIONS REPEATS

Every site follows the same opening of the scripted dig at 256 Hz. Run it on two revisions in turn. Equal
fingerprints mean the change between them altered no state on these commands.
"""

import hashlib
import json
import sys

import numpy as np

from hma.world.articulation import articulated_model
from hma.world.batch import Batch
from hma.world.dig import schedule
from hma.world.terrain import Terrain
from hma.world.throughput import measure

if __name__ == "__main__":
    out, worlds, dx, decisions, repeats = sys.argv[1], *(f(v) for f, v in zip((int, float, int, int), sys.argv[2:], strict=True))
    model = articulated_model(tracks=True, soil_dx=dx)
    soil = Terrain(model, worlds, dx, "cuda:0")
    batch = Batch(model, worlds, terrain=soil)
    steps = schedule()[0][:decisions].repeat(8, axis=0)
    row = measure(batch, np.repeat(steps[:, None], worlds, axis=1), repeats=repeats)
    states = [soil.pose, soil.height, soil.compaction, soil.tool.inventory]
    row["state_sha256"] = [hashlib.sha256(s.numpy().tobytes()).hexdigest() for s in states]
    row["cut_kg"] = float(soil.tool.inventory.numpy()[0, 0])
    with open(out, "x", encoding="utf-8") as f:
        json.dump(row, f, indent=1)
    print(json.dumps({k: row[k] for k in ("worlds", "decisions_per_s", "seconds", "runs", "state_sha256", "cut_kg")}))
