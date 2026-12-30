"""Real metal, an opening and the hanging side metal: how deep is the soil inside the visible chassis, and does the solver's guard stop?"""

import sys

sys.argv = [sys.argv[0], "x", "0", *sys.argv[1:]]
import mujoco as mj
import numpy as np
from belly_archive import scan

from hma.world.articulation import articulated_model
from hma.world.faults import MachineFault
from hma.world.terrain import Terrain

dx, n = 0.05, 400
model = articulated_model(tracks=True, soil_dx=dx)
t = Terrain(model, 1, dx, "cpu")
d = mj.MjData(model)
mj.mj_resetDataKeyframe(model, d, 0)
d.qpos[:7] = 0, 0, 0, 1, 0, 0, 0
mj.mj_kinematics(model, d)
pose = np.zeros((1, 5, 7), np.float32)
for k, b in enumerate((model.body("base").id, t.bucket, *t.guards)):
    pose[0, k] = [*d.xpos[b], *d.xquat[b, [1, 2, 3, 0]]]
t.pose.assign(pose)
for name, x, y, z in (
    ("cross-member", 0.45, 0, 0.5),
    ("cross-member, just touching", 0.45, 0, 0.45),
    ("just under the plate", 0.45, 0, 0.415),
    ("opening", 0.05, 0.65, 0.5),
    ("hanging side metal", 0.45, 0.68, 0.415),
    ("old centre point", 0.01, 0.01, 0.43),
    ("outside", 0.45, 0.9, 0.5),
):
    bed = np.zeros((n, n), np.float32)
    i, j = (int(np.floor((v + 10) / dx)) for v in (x, y))
    bed[i, j] = z
    r = scan(dx, bed, d.qpos[None, :7].copy(), np.array([0, 0]), np.zeros(0, int), np.zeros((0, 2)))
    t.height.assign(bed[None])
    t.invalid.zero_()
    try:
        t._check_pose()
        stop = bool(t.invalid.numpy()[0])
    except MachineFault:
        stop = True
    print(
        f"{sys.argv[3]:4} {name:28} top {z:.3f} guard {'stops ' if stop else 'passes'} | geometry: old {r['old']} new {r['new']} metal {r['metal']} by {r['deepest_metal_mm']:.0f} mm, {r['kinds']}"
    )
