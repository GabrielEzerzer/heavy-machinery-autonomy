"""Run chosen campaign jobs at another cell size with full state, to look at a contact flag.

    python flagged.py OUT DEVICE DX SOIL:INDEX ...

These are the jobs and movement challenges of `hma.world.qualify --profile campaign`. Each leaves
its result in OUT-SOIL-INDEX-DX.json and its commands and 32 Hz states in the npz of the same name.
"""

import json
import sys

import numpy as np

from hma.world.experiment import run
from hma.world.recording import provenance
from hma.world.scenario import Scenario
from hma.world.scoring import MAX_CONTACT_M
from hma.world.trials import Trials

out, device, dx, *names = sys.argv[1:]
for name in names:
    soil, index = name.rsplit(":", 1)
    job = Scenario(83 + int(index), "validation", soil)
    env = Trials(count=1, device=device, material=soil, dx=float(dx))
    path = f"{out}-{soil}-{index}-{float(dx) * 1000:.0f}"
    try:
        actions = np.stack([job.commands(challenge=True)], axis=1)
        result = run(env, [job], actions, record=True)["results"][0]
        env.save_inputs(path + ".npz")
    finally:
        env.close()
    record = dict(result=result, provenance=provenance(device))
    with open(path + ".json", "x", encoding="utf-8") as f:
        json.dump(record, f, indent=1, default=str)
    print(
        f"{name} {float(dx) * 1000:.0f} mm: nearest {result['runner_nearest_m'] * 1000:.1f} mm, "
        f"interpolated {result['steel_depth_m'] * 1000:.1f} mm, limit {MAX_CONTACT_M * 1000:.0f}, "
        f"inspect {result['inspect_contact']}, raw {result['max_step_residual_fraction']:.4f}, "
        f"delivered {result['delivered_kg']:.0f} kg, timeout {result['timeout']}"
    )
