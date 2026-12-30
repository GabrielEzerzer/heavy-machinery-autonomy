"""A real drive's machine poses at every solver step, replayed through the solver's guard over one planted column.

    python moving.py poses POSES.npy      drive 1.5 m on flat sand and keep the base, bucket and guard poses
    python moving.py check POSES.npy      first refusal by the guard, the plate and the visible chassis

The soil is planted for the check only, so it does not slump or push back, and a refusal does not end the pass.
"""

import sys

import mujoco as mj
import numpy as np

mode, path = sys.argv[1:3]
DX, HZ = 0.05, 256

if mode == "poses":
    import curl_timestep as probe

    probe.DX = DX
    s, t, rows = probe.Machine(HZ), 0, []
    keep, step = [], 0
    b = [s.model.body("base").id, s.terrain.bucket, *s.terrain.guards]
    for frame in range(32 + 32 + 144):
        speed = 0.3 * min(max(frame - 31, 0) / 32, 1)
        for k in range(HZ // probe.FPS):
            s.step(k, np.r_[probe.COMMANDS[0][:4], speed, speed])
            mj.mj_kinematics(s.model, s.data)
            keep.append(np.concatenate((s.data.xpos[b], s.data.xquat[b][:, [1, 2, 3, 0]]), 1))
    np.save(path, np.array(keep, np.float32))
    print("steps", len(keep), "travel", np.round(keep[-1][0, :3] - keep[0][0, :3], 4))
else:
    sys.argv = [sys.argv[0], "x", "0"]
    from belly_archive import scan

    from hma.world.articulation import articulated_model
    from hma.world.faults import MachineFault
    from hma.world.terrain import Terrain

    model, poses, n = articulated_model(tracks=True, soil_dx=DX), np.load(path), round(20 / DX)
    t = Terrain(model, 1, DX, "cpu")

    def first(flags):
        return int(np.argmax(flags)) if np.any(flags) else None

    for name, x, y, z in (
        ("hit, between the old points", 1.225, 0.325, 0.50),
        ("above the sunk plate, below the metal", 1.225, 0.325, 0.41),
        ("near miss, below the plate", 1.225, 0.325, 0.385),
        ("near miss, outside the plate", 1.225, 0.775, 0.50),
    ):
        bed = np.zeros((n, n), np.float32)
        bed[tuple(int(np.floor((v + 10) / DX)) for v in (x, y))] = z
        t.height.assign(bed[None])
        got = dict(guard=[], nine=[], plate=[], metal=[])
        for p in poses:
            t.pose.assign(p[None])
            t.invalid.zero_()
            try:
                t._check_pose()
                stop = bool(t.invalid.numpy()[0])
            except MachineFault:
                stop = True
            q = np.r_[p[0, :3], p[0, 6], p[0, 3:6]].astype(float)
            r = scan(DX, bed, q[None], np.array([0, 0]), np.zeros(0, int), np.zeros((0, 2)))
            for k, v in dict(guard=stop, nine=r["old"], plate=r["new"], metal=r["metal"]).items():
                got[k].append(bool(v))
        f = {k: first(v) for k, v in got.items()}
        print(
            name,
            "first step",
            f,
            "base x then",
            {k: None if v is None else round(float(poses[v, 0, 0]), 4) for k, v in f.items()},
            "guard differs from nine+plate at",
            sum(a != (b or c) for a, b, c in zip(got["guard"], got["nine"], got["plate"])),
            "steps; metal while guard silent",
            sum(m and not g for m, g in zip(got["metal"], got["guard"])),
        )
