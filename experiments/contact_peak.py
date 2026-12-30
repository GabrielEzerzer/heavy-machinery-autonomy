"""Look at a contact flag closely, from states, with a separate measurement of the overlap.

    python contact_peak.py same RECORDING.npz RESULT.json COMMANDS.npz RESULT.json
    python contact_peak.py replayed REPLAY.json
    python contact_peak.py steps OUT.npz RECORDING.npz FIRST LAST
    python contact_peak.py read OUT.json RECORDING.npz|STEPS.npz [FIRST LAST]
    python contact_peak.py trigger STEPS.npz

same checks a full recording against an older archive of commands: settings, job, commands, claims, soil and every
result field. replayed checks that a rerun on the card compared the whole trace and found no difference.

steps reruns a recording on the card up to tick LAST and keeps, for every physics step from tick FIRST, what the live
screen sees: the bucket and the bed after the machine moved and before the soil gives way. It also keeps the force on
the bucket steel alone, without the lip. The rerun must match the recording exactly at every tick.

read measures faces sampled every 5 mm. The nearest column counts for the runners only. The interpolated bed counts
for runners, shell and cheeks, each reported apart. A recording holds the end of every 32 Hz tick, after the soil gave
way, so it can miss the live peak. Steps can't. The live screen's own coarser samples are measured too, to reconcile
with its number. "Net unchanged" compares heights only: a cut and a deposit can cancel. OUT.svg draws the deepest
runner over the columns, up to 36 states around the peak. OUT.html plays them at a quarter of real speed.

trigger takes the live screen's own deepest runner sample, not the denser one, and follows that sample and the column
it stands on through the steps around it.
"""

import json
import sys

import numpy as np

RUNNERS = ("bucket_runner_1", "bucket_runner_2", "bucket_runner_3")
WALLS = ("bucket_shell", "bucket_cheek_1", "bucket_cheek_2")
YIELD_M = 0.025
SPACING_M = 0.005


def stop(message):
    raise SystemExit(f"STOP {message}")


def differing(a, b):
    return sorted(k for k in a.keys() | b.keys() if k not in a or k not in b or a[k] != b[k])


def same(recording, result, commands, earlier):
    from hma.world.trials import _read_inputs

    one, two = _read_inputs(recording), _read_inputs(commands)
    with np.load(recording) as a, np.load(commands) as b:
        x, y = (json.loads(d["config"].item()) for d in (a, b))
        if x["trace"] is not True or y["trace"] is not False:
            stop(f"trace flags are {x['trace']} and {y['trace']}")
        wrong = differing(*({k: v for k, v in c.items() if k not in ("trace", "input_sha256")} for c in (x, y)))
        wrong += [k for k in ("actions", "issued", "claims", "soil") if not np.array_equal(a[k], b[k])]
        summary = json.loads(a["w0_summary"].item())
    if one.inputs[:2] != two.inputs[:2] or one.trace_device is None or two.trace_device is not None:
        wrong.append("inputs")
    x, y = (json.load(open(p, encoding="utf-8"))["result"] for p in (result, earlier))
    wrong += [f"result {k}" for k in differing(x, y)] + [f"summary {k}" for k in differing(x, summary)]
    if wrong:
        stop("different: " + ", ".join(wrong))
    print(f"same settings, job, {len(one.inputs[2])} commands, claims, soil and {len(x)} result fields")


def replayed(path):
    text = open(path, encoding="utf-8").read()
    report, _ = json.JSONDecoder().raw_decode(text[text.index("{\n") :])
    flags = [r["inspect_contact"] for r in report["results"]]
    if report["trace_compared"] is not True or report["first_different_channel"] is not None:
        stop(f"compared {report['trace_compared']}, first difference {report['first_different_channel']}")
    print(f"whole trace compared, first_different_channel null, inspect_contact {flags}")


def steps(out, recording, first, last):
    import warp as wp

    from hma.world.recording import provenance
    from hma.world.trials import Trials, _read_inputs

    archive, first, last = _read_inputs(recording), int(first), int(last)
    config, jobs, actions, _ = archive.inputs
    device = archive.trace_device
    env = Trials(device=device, **config)
    t, per = env.terrain, env.hz // 32
    start, many = (first - 1) * per, (last - first + 1) * per
    n = t.height.shape[1]
    with wp.ScopedDevice(t.device):
        count = wp.zeros(1, dtype=int)
        bed = wp.zeros((many, n, n), dtype=wp.vec2)
        pose = wp.zeros(many, dtype=wp.transform)
        force = wp.zeros((many, 2), dtype=wp.spatial_vector)
        live = wp.zeros((many, 2), dtype=float)

    @wp.kernel
    def keep_bed(height: wp.array3d[float], packed: wp.array3d[float], count: wp.array[int], out: wp.array3d[wp.vec2]):
        i, j = wp.tid()
        s = count[0] - start
        if s >= 0 and s < many:
            out[s, i, j] = wp.vec2(height[0, i, j], packed[0, i, j])

    @wp.kernel
    def keep_pose(
        poses: wp.array2d[wp.transform],
        peak: wp.array2d[float],
        count: wp.array[int],
        out: wp.array[wp.transform],
        live: wp.array2d[float],
    ):
        s = count[0] - start
        if s >= 0 and s < many:
            out[s] = poses[0, 1]
            live[s, 0] = peak[0, 0]
            live[s, 1] = peak[0, 1]

    @wp.kernel
    def keep_force(wrench: wp.array2d[wp.spatial_vector], side: int, count: wp.array[int], out: wp.array2d[wp.spatial_vector]):
        s = count[0] - start
        if s >= 0 and s < many:
            out[s, side] = wrench[0, 1]

    @wp.kernel
    def advance(count: wp.array[int]):
        count[0] += 1

    screen, shell, done = t.screen.observe, t.shell.apply, env._engine.monitor.observe

    def look():
        screen()
        wp.launch(keep_bed, (n, n), [t.height, t.compaction, count, bed], device=t.device)
        wp.launch(keep_pose, 1, [t.pose, t.screen.peak, count, pose, live], device=t.device)

    def push(height, compaction, poses, velocity, wrench):
        wp.launch(keep_force, 1, [wrench, 0, count, force], device=t.device)
        shell(height, compaction, poses, velocity, wrench)
        wp.launch(keep_force, 1, [wrench, 1, count, force], device=t.device)

    def finish():
        done()
        wp.launch(advance, 1, [count], device=t.device)

    t.screen.observe, t.shell.apply, env._engine.monitor.observe = look, push, finish
    try:
        env.reset(jobs, record=True)
        for action in actions[:last]:
            env.step(action)
        if count.numpy()[0] != last * per:
            stop(f"{count.numpy()[0]} steps counted, {last * per} expected")
        trace = env._traces[0].arrays({})
        with np.load(recording) as a:
            for key in ("frames", "oil", "cells", "values", "cut_cells", "cut_kg", "particles"):
                mine, theirs = np.asarray(trace[key]), a[f"w0_{key}"]
                if not np.array_equal(mine, theirs[: len(mine)]):
                    stop(f"the rerun differs from the recording in {key}")
            for key in ("offsets", "cut_offsets", "packet_offsets"):
                if not np.array_equal(trace[key], a[f"w0_{key}"][: len(trace[key])]):
                    stop(f"the rerun differs from the recording in {key}")
        peaks, ticks = env._peaks[0].tolist(), env._peak_ticks[0].tolist()
        q = np.asarray(trace["frames"])
        np.savez_compressed(
            out,
            bed=bed.numpy(),
            pose=pose.numpy(),
            steel=force.numpy()[:, 1] - force.numpy()[:, 0],
            live=live.numpy(),
            tick=first + np.arange(many) // per,
            step=np.arange(many) % per,
            start=jobs[0].bed(env.dx),
            dx=env.dx,
            hz=env.hz,
            source=json.dumps(provenance(device), default=str),
        )
    finally:
        env.close()
    print(f"{many} steps kept, {len(q)} ticks match the recording, live peaks {peaks} at ticks {ticks}")


def geometry():
    """Points of each part in the bucket's frame, every 5 mm, then as the live screen samples them."""
    from hma.world.articulation import articulated_model
    from hma.world.shell import _triangles

    model = articulated_model(tracks=True, soil_dx=0.1)

    def fine(tris):
        points = [tris.reshape(-1, 3)]
        for a, b, c in tris:
            n = max(1, int(np.ceil(max(np.linalg.norm(b - a), np.linalg.norm(c - a), np.linalg.norm(c - b)) / SPACING_M)))
            i, j = np.triu_indices(n + 1)
            points.append(a + (i / n)[:, None] * (b - a) + ((j - i) / n)[:, None] * (c - a))
        return np.unique(np.vstack(points).round(7), axis=0)

    return model, {k: fine(np.vstack(list(_triangles(model, (k.removeprefix("bucket_"),))))) for k in RUNNERS + WALLS}


def screened(model, dx):
    from hma.world.monitor import _surface
    from hma.world.shell import _triangles

    return [
        np.unique(_surface(np.vstack(list(_triangles(model, p))), dx * 0.5).astype(np.float32), axis=0).astype(float)
        for p in (("runner",), ("shell", "cheek"))
    ]


def depths(height, dx, points):
    n = len(height)
    xy = np.clip(points[:, :2] / dx + (n - 1) / 2, 0, n - 1)
    cell = np.floor(xy + 0.5).astype(int)
    low = np.minimum(xy.astype(int), n - 2)
    (u, v), (i, j) = (xy - low).T, low.T
    bed = (1 - v) * ((1 - u) * height[i, j] + u * height[i + 1, j])
    bed += v * ((1 - u) * height[i, j + 1] + u * height[i + 1, j + 1])
    return cell, height[tuple(cell.T)] - points[:, 2], bed - points[:, 2]


def states(path, first, last):
    """Yield tick, step, bucket rotation and origin, bed, bed before, live peaks so far, steel force, other facts."""
    with np.load(path) as a:
        kept = {k: a[k] for k in a.files} if "bed" in a.files else None
    if kept is None:
        import mujoco as mj

        from hma.world.dig import Dig

        w = Dig(replay=path)
        yield w._dx, w.height.copy(), None, w.summary
        for i in range(1, last + 1):
            before = w.height.copy()
            w.index = i
            w._restore(i - 1)
            if i < first:
                continue
            mj.mj_fwdPosition(w.model, w.data)
            body = w.data.body("bucket")
            force = w.wrench[3:] - w.inventory[1] * w.model.opt.gravity
            change = slice(*w._cut_offsets[i : i + 2])
            cut = dict(zip(w._cut_cells[change].tolist(), w._cut_kg[change].tolist()))
            yield i, None, body.xmat.reshape(3, 3), body.xpos, w.height, before, None, force, cut
        return
    yield float(kept["dx"]), kept["start"], int(kept["hz"]), None
    for s in range(len(kept["pose"])):
        x, y, z, c = kept["pose"][s, 3:].astype(float)
        turn = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * c), 2 * (x * z + y * c)],
                [2 * (x * y + z * c), 1 - 2 * (x * x + z * z), 2 * (y * z - x * c)],
                [2 * (x * z - y * c), 2 * (y * z + x * c), 1 - 2 * (x * x + y * y)],
            ]
        )
        bed, before = (kept["bed"][max(0, k), :, :, 0].astype(float) for k in (s, s - 1))
        yield (
            int(kept["tick"][s]),
            int(kept["step"][s]),
            turn,
            kept["pose"][s, :3].astype(float),
            bed,
            before,
            kept["live"][s].tolist(),
            kept["steel"][s, 3:].astype(float),
            None,
        )


def draw(row, points, height, dx, at, heading):
    n, along = len(height), np.linspace(-0.6, 0.6, 481)
    line = at[:2] + along[:, None] * heading
    cell = np.floor(line / dx + n / 2).astype(int)
    x = (points[:, :2] - at[:2]) @ heading

    def place(p, z):
        return 300 + 480 * p, 150 - 480 * (z - at[2])

    ground = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(*place(along, height[tuple(cell.T)])))
    dots = "".join(
        '<circle cx="{:.1f}" cy="{:.1f}" r="1"/>'.format(*place(p, z))
        for p, z in np.unique(np.c_[x, points[:, 2]][np.abs(x) < 0.6].round(3), axis=0)
    )
    name = f"tick {row['tick']}" + ("" if row["step"] is None else f" step {row['step']}")
    return (
        f'<text x="8" y="16">{name}: runner on nearest column {row["nearest_mm"]:.1f} mm, on interpolated bed '
        f'{row["runner_interpolated_mm"]:.1f} mm</text><polyline points="{ground}" fill="none" stroke="#a60"/>'
        f'<g fill="#036">{dots}</g>'
    )


def read(out, path, first="1", last="0"):
    model, parts = geometry()
    source = states(path, int(first), int(last))
    dx, start, hz, summary = next(source)
    seen = screened(model, dx)
    rows, drawings, was = [], [], None
    for tick, step, turn, origin, height, before, live, force, cuts in source:
        world = {k: p @ turn.T + origin for k, p in parts.items()}
        found = {k: depths(height, dx, p) for k, p in world.items()}
        name = max(RUNNERS, key=lambda k: found[k][1].max())
        cell, nearest, _ = found[name]
        k = int(nearest.argmax())
        c = tuple(cell[k].tolist())
        deep = np.unique(np.vstack([found[r][0][found[r][1] > YIELD_M] for r in RUNNERS]), axis=0)
        now, then, first_height = (h[tuple(deep.T)] for h in (height, before, start))
        here = world[name][k]
        moved = None if was is None else (here - (parts[name][k] @ was[0].T + was[1])) * 1e3
        coarse = [depths(height, dx, p @ turn.T + origin) for p in seen]
        row = dict(
            tick=tick,
            step=step,
            runner=name,
            nearest_mm=1e3 * nearest[k],
            runner_interpolated_mm=1e3 * max(found[r][2].max() for r in RUNNERS),
            shell_interpolated_mm=1e3 * found["bucket_shell"][2].max(),
            cheek_interpolated_mm=1e3 * max(found[r][2].max() for r in WALLS[1:]),
            screen_nearest_mm=1e3 * coarse[0][1].max(),
            screen_interpolated_mm=1e3 * max(x[2].max() for x in coarse),
            live_peaks_so_far_mm=None if live is None else [1e3 * x for x in live],
            column=c,
            point_m=here.tolist(),
            column_start_mm=1e3 * float(start[c]),
            column_before_mm=1e3 * float(before[c]),
            column_now_mm=1e3 * float(height[c]),
            neighbours_mm=(1e3 * height[c[0] - 1 : c[0] + 2, c[1] - 1 : c[1] + 2]).tolist(),
            column_cut_kg=None if cuts is None else cuts.get(int(np.ravel_multi_index(c, height.shape)), 0.0),
            steel_moved_mm=None if moved is None else moved.tolist(),
            force_n=force.tolist(),
            force_covers="lip and steel" if step is None else "steel only",
            columns_over_yield=len(deep),
            net_unchanged_since_start=int((now == first_height).sum()),
            net_unchanged_since_last=int((now == then).sum()),
        )
        rows.append(row)
        was = turn.copy(), np.array(origin)
        heading = turn[:2, 0] / np.linalg.norm(turn[:2, 0])
        drawings.append((row, world[name], height.copy(), dx, here.copy(), heading))
        travel = 0.0 if moved is None else np.linalg.norm(moved[:2])
        print(
            f"{tick}{'' if step is None else '.' + str(step)} {name[-1]} nearest {row['nearest_mm']:.1f}, interp runner "
            f"{row['runner_interpolated_mm']:.1f} shell {row['shell_interpolated_mm']:.1f} cheek "
            f"{row['cheek_interpolated_mm']:.1f}, as screened {row['screen_nearest_mm']:.2f}/"
            f"{row['screen_interpolated_mm']:.2f} mm, column {c} {row['column_start_mm']:.1f}>{row['column_before_mm']:.1f}"
            f">{row['column_now_mm']:.1f} mm, point moved {travel:.1f} mm level, force {np.linalg.norm(force) / 1e3:.2f} kN, "
            f"over yield {len(deep)}, net unchanged {row['net_unchanged_since_start']} ever {row['net_unchanged_since_last']} last"
        )
    for key in ("screen_nearest_mm", "screen_interpolated_mm"):
        top = max(rows, key=lambda r: r[key])
        print(f"largest {key} {top[key]:.3f} at tick {top['tick']} step {top['step']}")
    with open(out, "x", encoding="utf-8") as f:
        json.dump(dict(dx=dx, hz=hz, summary=summary, rows=rows), f, indent=1)
    top = max(range(len(rows)), key=lambda i: rows[i]["nearest_mm"])
    begin = max(0, min(top - 18, len(rows) - 36))
    shown = [draw(*d) for d in drawings[begin : begin + 36]]
    name, style = out.removesuffix(".json"), 'xmlns="http://www.w3.org/2000/svg" font-family="sans-serif" font-size="13"'
    body = "".join(f'<g transform="translate({600 * (i % 4)},{300 * (i // 4)})">{d}</g>' for i, d in enumerate(shown))
    with open(name + ".svg", "x", encoding="utf-8") as f:
        size = f'width="2400" height="{300 * -(-len(shown) // 4)}"'
        f.write(f'<svg {style} {size}><rect width="100%" height="100%" fill="#fff"/>{body}</svg>')
    wait = 4000 / (hz or 32)
    with open(name + ".html", "x", encoding="utf-8") as f:
        f.write(
            f'<!doctype html><meta charset="utf-8"><title>Quarter speed</title><svg {style} viewBox="0 0 600 300" '
            f'width="1200">{"".join(f"<g>{d}</g>" for d in shown)}</svg><script>const g=[...document.querySelectorAll('
            f'"svg>g")];let i=0;setInterval(()=>{{g.forEach((e,k)=>e.style.display=k==i?"":"none");i=(i+1)%g.length}},'
            f"{wait})</script>"
        )


def trigger(path):
    model, _ = geometry()
    source = states(path, 0, 0)
    dx, start, hz, _ = next(source)
    points = screened(model, dx)[0]
    kept = []
    for tick, step, turn, origin, height, _, live, force, _ in source:
        world = points @ turn.T + origin
        cell, nearest, _ = depths(height, dx, world)
        kept.append((tick, step, world, cell, 1e3 * nearest, height, 1e3 * live[0], force))
    top = max(range(len(kept)), key=lambda s: kept[s][4].max())
    k = int(kept[top][4].argmax())
    c = tuple(kept[top][3][k].tolist())
    over = [f"{t}.{s} {(d > 50).sum()} samples" for t, s, _, _, d, *_ in kept if d.max() > 50]
    print(f"{hz} Hz, over 50 mm: {over}. Deepest at {kept[top][0]}.{kept[top][1]}: sample {k} at {points[k].round(4).tolist()}")
    print(f"in the bucket's frame, on column {c}, which began at {1e3 * start[c]:.3f} mm")
    for s in range(top - 4, min(top + 5, len(kept))):
        tick, step, world, cell, deep, height, live, force = kept[s]
        moved, sunk = 1e3 * (world[k] - kept[s - 1][2][k]), 1e3 * (height[c] - kept[s - 1][5][c])
        print(
            f"{tick}.{step} sample {deep[k]:.3f} mm on column {tuple(cell[k].tolist())}, live peak so far {live:.3f}; column {c} "
            f"at {1e3 * height[c]:.3f}, changed {sunk:+.3f}; sample moved {np.hypot(*moved[:2]):.2f} level {moved[2]:+.2f} up mm; "
            f"all bucket steel {np.linalg.norm(force) / 1e3:.2f} kN"
        )


if __name__ == "__main__":
    dict(same=same, replayed=replayed, steps=steps, read=read, trigger=trigger)[sys.argv[1]](*sys.argv[2:])
