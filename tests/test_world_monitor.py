"""Check per-substep accounting independently of the 32 Hz excavation recording."""


import numpy as np
import pytest

from hma.world import hydraulic, pumps, transmission
from hma.world.articulation import articulated_model
from hma.world.dig import Dig

pytest.importorskip("warp")


def test_native_substeps_and_reset():
    w = Dig(device="cpu", dx=0.1)
    monitor = w.monitor
    before = monitor.read()
    initial = float(w.circuit.sample["stored"])
    samples, tilts, work = [], [], []
    for row in w.commands[:8]:
        start = w.data.qpos[7:].copy()
        w._cpu(row[None])
        work.append(w.data.actuator_force * (w.data.qpos[7:] - start))
        samples.append(w.circuit.sample.copy())
        tilts.append(2 * np.arcsin(np.linalg.norm(w.data.qpos[4:6])))
    oil = np.array(samples)
    shaft = oil["shaft"].sum() / w.hz
    expected = {
        "shaft_j": shaft,
        "positive_work_j": np.maximum(work, 0).sum(),
        "peak_resistance_n": 0.0,
        "residual_j": shaft
        - oil["loss"].sum() / w.hz
        - oil["work"].sum()
        - (oil["stored"][-1] - initial),
        "max_step_residual_fraction": np.max(abs(oil["residual"]) * w.hz / oil["shaft"]),
        "max_power_w": oil["shaft"].max(),
        "max_pressure_pa": oil["pressure"].max(),
        "longest_unsupported_s": 0.0,
        "peak_tilt_rad": max(tilts),
        "steps": len(samples),
    }
    summary = monitor.read()
    for key, value in expected.items():
        assert before[key].shape == (1,) and before[key][0] == 0
        assert summary[key][0] == pytest.approx(value, abs=1e-10)
    w.reset()
    assert all(not values.any() for values in monitor.read().values())
    w.step()
    assert monitor.read()["steps"][0] == len(samples)
    assert monitor.read()["shaft_j"][0] == summary["shaft_j"][0]


def test_balanced_loss_cannot_hide_false_actuator_work(monkeypatch):
    from hma.world.scenario import Scenario
    from hma.world.trials import Trials

    env = Trials(dx=0.1)
    job = Scenario(83)
    env.reset([job])
    circuit = env._cpu.circuit
    settle = circuit.settle

    def damage(data):
        settle(data)
        if data.time == 1 / env.hz:
            circuit.sample["work"] -= 1000
            circuit.sample["loss"] += 256000

    monkeypatch.setattr(circuit, "settle", damage)
    with pytest.raises(RuntimeError, match="substep actuator work"):
        env.step(job.commands()[:1])
    with pytest.raises(RuntimeError, match="valid"):
        env.finish()
    env.reset([job])
    env.step(job.commands()[:1])
    assert env.finish()[0]["positive_work_j"] > 0


def _braking(device):
    """Drive off from rest at 1.4 m/s for one second, then stop the belts at once."""
    from hma.world.scenario import Scenario
    from hma.world.trials import Trials

    class Level(Scenario):
        def bed(self, dx):
            return np.zeros((round(20 / dx),) * 2, np.float32)

    env = Trials(dx=0.1, device=device)
    env.reset([Level(1)])
    start = env.state()[0][0, 7:11]
    stow = np.radians([0, -55, 140, 98])
    commands = np.zeros((100, 1, 6))
    commands[:, 0, :4] = start + (stow - start) * np.minimum(1, np.arange(100) / 64)[:, None]
    commands[64:96, 0, 4:] = 1.4
    return env, commands


def test_hard_braking_leaves_little_energy_unbalanced(device):
    env, commands = _braking(device)
    for row in commands:
        env.step(row)
    summary = env._engine.monitor.read()
    assert 0 < summary["max_step_residual_fraction"][0] < 0.02
    assert abs(summary["residual_j"][0]) < 1e-3 * summary["shaft_j"][0]


@pytest.mark.parametrize("tick", [10, 80, 96])
@pytest.mark.parametrize("fault", ["loss", "stored", "lag"])
def test_small_leak_is_caught_even_while_braking(monkeypatch, tick, fault):
    env, commands = _braking("cpu")
    circuit = env._cpu.circuit
    settle = circuit.settle

    def damage(data):
        settle(data)
        if env.tick == tick:
            s = circuit.sample
            leak = 0.025 * s["shaft"] * circuit.dt
            if fault == "lag":
                circuit.lag += leak
            else:
                s[fault] += leak / (circuit.dt if fault == "loss" else 1)
                s["residual"] -= leak

    monkeypatch.setattr(circuit, "settle", damage)
    with pytest.raises(RuntimeError, match="substep hydraulic energy"):
        for row in commands:
            env.step(row)
    assert env.tick == tick


def test_push_at_a_wrong_pressure_is_caught(monkeypatch, device):
    import warp as wp

    if device == "cpu":
        from hma.world.dig import mj as solver
    else:
        from hma.world.batch import mjw as solver

    @wp.kernel
    def push(ctrl: wp.array2d[float]):
        w, j = wp.tid()
        ctrl[w, j] *= 1.05

    name = "mj_step2" if device == "cpu" else "step2"
    step = getattr(solver, name)

    def advance(model, data):
        if device == "cpu":
            data.ctrl *= 1.05
        else:
            wp.launch(push, data.ctrl.shape, [data.ctrl], device=device)
        step(model, data)

    monkeypatch.setattr(solver, name, advance)
    env, commands = _braking(device)
    with pytest.raises(RuntimeError, match="substep hydraulic energy"):
        for row in commands[:64]:
            env.step(row)


def test_wrongly_expected_pressure_cannot_excuse_itself(monkeypatch):
    env, commands = _braking("cpu")
    circuit = env._cpu.circuit
    apply, sweep = circuit.apply, circuit._sweep

    def push(*args, **kwargs):
        def wrong(swept):
            result, bypass = sweep(swept)
            return result._replace(mean=1.05 * result.mean), bypass

        circuit._sweep = wrong
        apply(*args, **kwargs)
        circuit._sweep = sweep

    monkeypatch.setattr(circuit, "apply", push)
    with pytest.raises(RuntimeError, match="substep hydraulic energy"):
        for row in commands[:64]:
            env.step(row)


def test_work_uses_solver_force_and_not_requested_torque():
    w = Dig(device="cpu", dx=0.1)
    w.model.actuator_gear[1, 0] *= 0.5
    with pytest.raises(RuntimeError, match="substep actuator work"):
        w.step()


@pytest.mark.parametrize("kg", [0, 50])
@pytest.mark.parametrize("contact", [0, 500])
def test_resistance_excludes_payload_and_keeps_intermediate_peak(monkeypatch, kg, contact):
    w = Dig(device="cpu", dx=0.1)
    terrain = w.terrain
    apply = terrain.shell.apply

    def load(*args):
        apply(*args)
        if contact and w.data.time == 1 / w.hz:
            terrain.wrench.numpy()[0, 1, 3:] += [300, 0, 400]

    monkeypatch.setattr(terrain.shell, "apply", load)
    terrain.tool.inventory.numpy()[0, :2] = kg
    w.step()
    if kg:
        assert w.tool_force > 0
    assert w.monitor.read()["peak_resistance_n"][0] == pytest.approx(contact, abs=1e-4)
    w.reset()
    assert w.monitor.read()["peak_resistance_n"][0] == 0


def test_interior_overlap_between_decisions_survives_until_reset(monkeypatch):
    from hma.world.verify import _RUNNERS, _overlap

    w = Dig(device="cpu", dx=0.1)
    w.height[148, 96] = 1.0
    names = (*_RUNNERS, "bucket_shell", "bucket_cheek_1", "bucket_cheek_2")
    assert max(_overlap(w, name)[1] for name in names) < 0
    terrain = w.terrain
    check = terrain._check_pose

    def transient():
        if w.data.time == 1 / w.hz:
            height = terrain.height.numpy()
            height[0, 148, 96] = 1.0
            check()
            height[0, 148, 96] = 0.0
        else:
            check()

    monkeypatch.setattr(terrain, "_check_pose", transient)
    w.step()
    assert w.height[148, 96] == 0
    assert terrain.screen.peak.numpy()[0, 1] > 0.05
    w.reset()
    assert not terrain.screen.peak.numpy().any()


@pytest.mark.parametrize(
    "part,i,j,height", [("arm", 146, 98, 2.4), ("boom", 128, 98, 4.6), ("upper", 83, 104, 1.1)]
)
def test_unsupported_berm_contact_is_rejected(part, i, j, height):
    w = Dig(device="cpu", dx=0.1)
    w.terrain.height.numpy()[0, i - 1 : i + 2, j - 1 : j + 2] = height
    with pytest.raises(RuntimeError, match=f"unsupported soil contact on {part}"):
        w.step()
    w.reset()
    w.step()


def _depth(height, pose, p, dx):
    """The deepest of some points of a link, straight from the interpolated ground."""
    dx *= 200 / len(height)
    edge = len(height) - 1
    (x, y, z, s), p = pose[3:].astype(float), p.astype(float)
    axis = np.array([x, y, z])
    p = pose[:3] + p + 2 * np.cross(axis, np.cross(axis, p) + s * p)
    u, v = np.clip(p[:, :2] / dx + 0.5 * edge, 0, edge).T
    i, j = np.minimum(u.astype(int), edge - 1), np.minimum(v.astype(int), edge - 1)
    low = height[i, j] + (u - i) * (height[i + 1, j] - height[i, j])
    high = height[i, j + 1] + (u - i) * (height[i + 1, j + 1] - height[i, j + 1])
    return (low + (v - j) * (high - low) - p[:, 2]).max()


def _points(terrain, part):
    """Every sample tested on a link, or a dense cover of the bucket, which is not sampled."""
    from hma.world.monitor import _surface
    from hma.world.shell import _triangles

    if part == 1:
        names = ("runner", "shell", "cheek")
        return _surface(np.vstack(list(_triangles(terrain.model, names))), 0.005)
    inputs = terrain.screen._launches[0][2]
    points, first, parts = (inputs[i].numpy() for i in (3, 4, 7))
    return points[np.repeat(parts, np.diff(first)) == part]


@pytest.mark.parametrize("ground", ["flat", "slope", "heap", "rough"])
@pytest.mark.parametrize("part", [1, 2, 3, 4])
def test_skipping_clear_steel_never_misses_a_touch(ground, part):
    w = Dig(device="cpu", dx=0.1)
    terrain, screen = w.terrain, w.terrain.screen
    grid = (np.arange(200) - 99.5) * 0.1
    x, y = np.meshgrid(grid, grid, indexing="ij")
    rng = np.random.default_rng(part)
    points = _points(terrain, part)
    for _ in range(6):
        pose = np.zeros((5, 7), np.float32)
        pose[:, 2], pose[:, 6] = 50, 1
        turn = rng.normal(size=4)
        pose[part] = [*rng.uniform(-3, 3, 2), 0, *(turn / np.linalg.norm(turn))]
        height = np.zeros((200, 200), np.float32)
        if ground == "slope":
            height[:] = 0.6 * x - 0.4 * y
        elif ground == "heap":
            height[:] = 1.5 * np.exp(-((x - pose[part, 0]) ** 2 + (y - pose[part, 1]) ** 2))
        cells = height.repeat(4, axis=0).repeat(4, axis=1)
        if ground == "rough":
            within = rng.uniform(-0.1, 0.1, (200, 200, 16)).astype(np.float32)
            terrain.tool._subcells.numpy()[0, :, :, :16] = within
            terrain.tool.uneven.numpy()[0] = within.max()
            cells += within.reshape(200, 200, 4, 4).swapaxes(1, 2).reshape(800, 800)
        rest = _depth(cells, pose[part], points, 0.1)
        if part == 1:
            pose[1, 2] = -5
            terrain.height.numpy()[0], terrain.pose.numpy()[0] = height, pose
            screen.peak.zero_()
            screen.observe()
            deepest = screen.peak.numpy()[0, 1] - 5
            assert -1e-5 < deepest - rest < (1e-3 if ground == "flat" else 0.02)
            rest = deepest
        for sink in (-0.01, -1e-4, 1e-4, 0.01):
            pose[part, 2] = rest - sink
            terrain.height.numpy()[0], terrain.pose.numpy()[0] = height, pose
            screen.peak.zero_()
            screen.guard.zero_()
            screen.observe()
            peak, guard = screen.peak.numpy()[0, 1], int(screen.guard.numpy()[0])
            assert guard == (1 << (part - 2) if part > 1 and sink > 0 else 0)
            assert peak == pytest.approx(max(sink, 0) if part == 1 else 0, abs=2e-5)


@pytest.mark.parametrize("dx", [0.1, 0.05])
@pytest.mark.parametrize("part", ["runner", "shell", "cheek"])
def test_a_lone_contact_cell_under_a_face_is_measured_in_full(part, dx):
    import warp as wp

    from hma.world.column import SIDE
    from hma.world.shell import _triangles
    from hma.world.terrain import Terrain

    model = articulated_model(tracks=True, soil_dx=dx)
    terrain = Terrain(model, 1, dx, "cpu")
    terrain.pose.fill_(wp.transform(wp.vec3(0.0, 0.0, 50.0), wp.quat_identity()))
    turn = np.array([0.1, -0.7, 0.1, 0.7])
    faces = np.vstack(list(_triangles(model, (part,)))).astype(float)
    faces += 2 * np.cross(turn[:3], np.cross(turn[:3], faces) + turn[3] * faces)
    flat = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])[:, 2]
    cells = terrain.tool._subcells.numpy()[0]
    for face in faces[np.argsort(-abs(flat))[:8]]:
        for share in ([0.45, 0.35, 0.2], [0.2, 0.45, 0.35]):
            middle = 0.5 * dx / SIDE
            terrain.pose.numpy()[0, 1] = [*(middle - np.array(share) @ face), *turn]
            terrain.height.fill_(-3.0)
            cells[:] = -3.0
            half = len(cells) // 2
            cells[half, half, 0] = middle + 0.06
            terrain.height.numpy()[0, half, half] = cells[half, half, -1] = cells[
                half, half, :-1
            ].mean()
            terrain.tool.uneven.fill_(4.0)
            terrain.screen.peak.zero_()
            terrain.screen.observe()
            runner, steel = terrain.screen.peak.numpy()[0]
            assert steel > 0.06 - 1e-5
            assert part != "runner" or runner > 0.06 - 1e-5


def _dig(ticks):
    """A dig on the CPU whose steps weigh only the soil that changed, as they do on CUDA."""
    from hma.world.monitor import Audit
    from hma.world.scenario import Scenario
    from hma.world.trials import Trials

    env, job = Trials(dx=0.1), Scenario(19)
    env._engine.monitor.audit = audit = Audit(env._terrain, whole=False)
    env.reset([job])
    commands = job.commands()
    return env, audit, np.concatenate([commands[:235:6], commands[235:345:2]])[:ticks, None]


def test_the_soil_each_kernel_reports_is_all_that_changes(monkeypatch):
    import warp as wp

    env, audit, commands = _dig(60)
    terrain = env._terrain
    height = terrain.height.numpy()
    height[0, 40:44, 40:44] = 0.8
    height[0, 98:102, 108:112] = 0.03
    audit.reset(height, audit.stored.numpy())
    writers = {n: getattr(terrain, n) for n in ("tracks", "tool", "shell", "slopes")}
    parts = {name: wp.zeros(1, dtype=wp.float64, device="cpu") for name in writers}
    for name, writer in writers.items():
        writer.change = parts[name]
    start = audit.initial.numpy()[0]
    observe, worst, used, flown = audit.observe, [], set(), []

    def compare(oil, lag, flags):
        audit.change.numpy()[0] = moved = sum(p.numpy()[0] for p in parts.values())
        bed = sum(a.numpy().sum(dtype=float) for a in (terrain.height, terrain.compaction))
        worst.append(abs(start + moved - bed))
        used.update(name for name in parts if parts[name].numpy()[0])
        flown.append(terrain.tool.airborne.numpy()[0])
        observe(oil, lag, flags)

    monkeypatch.setattr(audit, "observe", compare)
    for row in commands:
        env.step(row)
    assert len(worst) == 8 * len(commands) and max(worst) < 1e-12
    assert used == {"tracks", "tool", "shell", "slopes"}
    assert np.diff(flown).max() > 0 > np.diff(flown).min()


@pytest.mark.parametrize("sign", [-1, 1])
def test_soil_that_no_kernel_reports_is_caught_when_the_bed_is_weighed(sign):
    from hma.world.monitor import _MASS

    env, audit, commands = _dig(2)
    env.step(commands[0])
    monitor = env._engine.monitor
    flags = monitor._flags
    env._terrain.height.numpy()[0, 10, 10] += sign * 0.05
    audit.observe(monitor._oil, monitor._lag, flags)
    assert not flags.numpy()[0] & _MASS
    audit.end(flags)
    assert flags.numpy()[0] & _MASS


@pytest.mark.parametrize("sign", [-1, 1])
def test_soil_that_a_kernel_loses_or_gains_is_caught_in_the_same_step(monkeypatch, sign):
    env, audit, commands = _dig(2)
    env.step(commands[0])
    slopes, seen = env._terrain.slopes.relax, []

    def leak(*args):
        slopes(*args)
        audit.change.numpy()[0] += sign * 0.05
        seen.append(env.data.time)

    monkeypatch.setattr(env._terrain.slopes, "relax", leak)
    with pytest.raises(RuntimeError, match="substep soil mass"):
        env.step(commands[1])
    assert len(seen) == 1


def test_contact_and_audit_masked_reset():
    import warp as wp

    from hma.world.gpu_hydraulic import Sample
    from hma.world.monitor import Audit
    from hma.world.terrain import Terrain

    w = Dig(device="cpu", dx=0.1)
    w.terrain._pose_cpu(w.data)
    t = Terrain(w.model, 2, 0.1, "cpu")
    t.pose.numpy()[:] = w.terrain.pose.numpy()
    t.height.numpy()[:, 148, 96] = 1.0
    t.height.numpy()[:, 145:148, 97:100] = 2.4
    t.screen.observe()
    audit = Audit(t)
    audit.reset(t.height.numpy(), [10.0, 20.0])
    audit.change.numpy()[:] = [0.3, 0.4]
    initial = audit.initial.numpy().copy()
    peaks = t.screen.peak.numpy().copy()
    assert (peaks > 0.05).all()
    oil = wp.zeros(2, dtype=Sample, device="cpu")
    oil.numpy()["stored"] = [5.0, 6.0]
    audit.restart(oil, wp.array([0, -1], dtype=int, device="cpu"))
    t.reset(np.array([True, False]))
    np.testing.assert_array_equal(audit.initial.numpy(), [0, initial[1]])
    np.testing.assert_array_equal(audit.change.numpy(), [0, 0.4])
    np.testing.assert_array_equal(audit.stored.numpy(), [5, 20])
    np.testing.assert_array_equal(t.screen.peak.numpy(), [np.zeros(2), peaks[1]])
    with pytest.raises(RuntimeError, match=r"arm in worlds \[1\]"):
        t.check()
    t.reset()
    t.check()


def test_unloaded_streak_ignores_settling_and_resets_on_either_track(monkeypatch):
    w = Dig(device="cpu", dx=0.1)
    loads = w.terrain.tracks.loads.numpy()[0]
    sequence = iter([(0, 0)] * (w.hz + 2) + [(1, 0), (0, 0), (0, 1)] + [(0, 0)] * 3)
    settle = w.circuit.settle

    def override(data):
        settle(data)
        loads[:] = next(sequence)

    monkeypatch.setattr(w.circuit, "settle", override)
    w._cpu(w.commands[: w.hz + 3])
    assert w.monitor.read()["longest_unsupported_s"][0] == 2 / w.hz
    w._cpu(w.commands[:5])
    assert w.monitor.read()["longest_unsupported_s"][0] == 3 / w.hz


@pytest.mark.parametrize(
    "name,value",
    [
        ("loss", -1.0),
        ("shaft", hydraulic.RATED + 1),
        ("pressure", transmission.LIMIT[0, 0] + 1),
        ("rail", pumps.RELIEF + 1),
        ("work", np.nan),
        ("makeup", np.inf),
    ],
)
def test_invalid_intermediate_sample_is_rejected(monkeypatch, name, value):
    w = Dig(device="cpu", dx=0.1)
    settle = w.circuit.settle

    def damage(data):
        settle(data)
        if data.time == 1 / w.hz:
            w.circuit.sample[name].flat[0] = value

    monkeypatch.setattr(w.circuit, "settle", damage)
    with pytest.raises(RuntimeError, match="Invalid"):
        w._cpu(w.commands[:3])


@pytest.mark.cuda
def test_cuda_graph_and_masked_reset():
    from hma.world.articulation import articulated_model
    from hma.world.batch import Batch
    from hma.world.dig import schedule
    from hma.world.terrain import Terrain

    model = articulated_model(tracks=True, soil_dx=0.1)
    batch = Batch(model, 2, terrain=Terrain(model, 2, 0.1, "cuda:0"))
    block = np.repeat(schedule()[0][:8, None], 2, axis=1)
    block[:, 1, 0] += 0.1
    batch.run(block)
    before = batch.monitor.read()
    assert before["shaft_j"][0] != before["shaft_j"][1]
    screen = batch.terrain.screen
    screen.peak.assign(np.full((2, 2), 0.2, np.float32))
    batch.reset(np.array([True, False]))
    np.testing.assert_allclose(screen.peak.numpy(), [[0, 0], [0.2, 0.2]])
    for name, value in batch.monitor.read().items():
        np.testing.assert_array_equal(value, [0, before[name][1]])
    batch.run(block[:1])
    after = batch.monitor.read()
    _, _, _, oil = batch.snapshot()
    np.testing.assert_array_equal(after["steps"], [1, 9])
    for name, delta in (("shaft_j", oil["shaft"] * batch.dt), ("residual_j", oil["residual"])):
        np.testing.assert_allclose(after[name], delta + [0, before[name][1]], atol=1e-10)
    assert after["max_pressure_pa"][0] == oil["pressure"][0].max()
    assert after["max_power_w"][0] == oil["shaft"][0]
    batch.reset()
    assert all(not values.any() for values in batch.monitor.read().values())


@pytest.mark.cuda
def test_cuda_graph_catches_offsetting_work_and_loss(monkeypatch):
    import warp as wp

    from hma.world.gpu_hydraulic import Sample
    from hma.world.scenario import Scenario
    from hma.world.trials import Trials

    @wp.kernel
    def damage(oil: wp.array[Sample], cursor: wp.array[int]):
        if cursor[1] == 1:
            sample = oil[1]
            sample.work -= wp.float64(1000)
            sample.loss += wp.float64(256000)
            oil[1] = sample

    env = Trials(2, dx=0.1, device="cuda:0")
    jobs = [Scenario(0), Scenario(83)]
    env.reset(jobs)
    batch = env._engine
    observe = batch.monitor.observe

    def corrupt():
        wp.launch(damage, 1, [batch._samples, batch._cursor], device=batch.device)
        observe()

    monkeypatch.setattr(batch.monitor, "observe", corrupt)
    with pytest.raises(RuntimeError, match=r"actuator work balance in worlds \[1\]"):
        env.step(np.stack([job.commands()[0] for job in jobs]))
