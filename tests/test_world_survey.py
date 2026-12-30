import numpy as np
import pytest

from hma.machine.kinematics import SWING_HEIGHT
from hma.world import mapping, survey
from hma.world.camera import intrinsics, mount
from hma.world.depth import range_noise
from hma.world.dig import FPS
from hma.world.memory import CELL, CURRENT, DISTURBED, GAP, HALF, UNKNOWN, Memory, change
from hma.world.onboard import STILL_TICKS, Exposure, Onboard, Tool, rays

MATRIX, MOUNT = intrinsics(), mount()
SHAPE = (180, 320)
JOINT = np.radians([0, 40, -100, -40])


def looking(swing=0.0, lift=0.0):
    c, s = np.cos(swing), np.sin(swing)
    turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return np.column_stack([turn @ MOUNT[:, :3], turn @ MOUNT[:, 3] + [0, 0, SWING_HEIGHT + lift]])


def cast(pose, blocks=(), ground=0.0):
    """Depth of level ground and axis-aligned boxes given as (low corner, high corner)."""
    direction = rays(MATRIX, SHAPE) @ pose[:, :3].T
    eye = pose[:, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        depth = (ground - eye[2]) / direction[..., 2]
        depth[depth <= 0] = np.inf
        for low, high in blocks:
            a, b = (np.array(low) - eye) / direction, (np.array(high) - eye) / direction
            enter, leave = np.minimum(a, b).max(axis=-1), np.maximum(a, b).min(axis=-1)
            hit = (enter < leave) & (enter > 0)
            depth[hit] = np.minimum(depth[hit], enter[hit])
    depth[(depth < 0.6) | (depth > 8)] = np.nan
    return depth


def look(memory, time_s, *, swing=0.0, times=6, assumed=None, **scene):
    pose = looking(swing, scene.pop("lift", 0.0))
    depth = cast(pose, **scene)
    for i in range(times):
        memory.fuse(
            Exposure(
                time_s + i / 16,
                depth,
                np.zeros(SHAPE, bool),
                MATRIX,
                pose if assumed is None else assumed,
            )
        )


def cell(x, y):
    return int((x + HALF) / CELL), int((y + HALF) / CELL)


def test_level_ground_keeps_scale_from_two_views_and_leaves_the_rest_unknown():
    memory = Memory()
    look(memory, 0.0)
    look(memory, 1.0, swing=0.8)
    view = memory.terrain()
    seen = view["state"] == CURRENT
    assert seen.sum() > 10_000
    np.testing.assert_allclose(view["height"][seen], 0, atol=1e-6)
    assert view["state"][cell(-5, 0)] == UNKNOWN and np.isnan(view["height"][cell(-5, 0)])
    assert view["seen_s"][cell(4, 2.5)] >= 1


def test_a_column_holds_the_ground_and_a_surface_above_it():
    memory = Memory()
    plate = ([4.0, -0.5, 0.95], [4.8, 0.5, 1.0])
    look(memory, 0.0)
    look(memory, 1.0, blocks=[plate])
    surfaces = memory.surfaces()
    column = np.abs(surfaces["points"][:, :2] - [4.425, 0.025]).max(axis=1) < 0.01
    np.testing.assert_allclose(sorted(surfaces["points"][column, 2]), [0, 1], atol=0.01)
    before = memory.stacked()
    assert before > 50
    memory.touch(Tool(2.0, np.array([[4.4, 0.0, 0.02]]), np.pi))
    assert memory.stacked() < before
    assert memory.terrain()["height"][cell(4.425, 0.025)] == pytest.approx(1, abs=0.01)


def test_ground_that_drops_replaces_the_old_surface():
    memory = Memory()
    look(memory, 0.0, blocks=[([4, -0.5, -1], [4.8, 0.5, 0.3])])
    assert memory.terrain()["height"][cell(4.4, 0)] == pytest.approx(0.3, abs=0.01)
    look(memory, 1.0)
    view = memory.terrain()
    assert view["height"][cell(4.4, 0)] == pytest.approx(0, abs=0.01)


def test_contact_withdraws_ground_until_it_is_seen_again():
    memory = Memory()
    look(memory, 0.0)
    before = memory.terrain()
    memory.touch(Tool(1.0, np.array([[4.0, 0.0, 0.5]]), np.pi))
    assert memory.terrain()["state"][cell(4, 0)] == CURRENT
    memory.touch(Tool(1.1, np.array([[4.0, 0.0, 0.02]]), np.pi))
    hidden = memory.terrain()
    assert hidden["state"][cell(4, 0)] == DISTURBED
    assert hidden["state"][cell(4, 0.6)] == CURRENT
    assert np.isnan(change(before, hidden)[0][cell(4, 0)])
    look(memory, 2.0, ground=-0.2)
    delta, _ = change(before, memory.terrain())
    assert delta[cell(4, 0)] == pytest.approx(-0.2, abs=0.01)


def test_a_sinking_machine_does_not_raise_undisturbed_ground():
    memory = Memory()
    look(memory, 0.0, times=20)
    before = memory.terrain()
    look(memory, 2.0, times=8, lift=-0.015, assumed=looking())
    assert memory.lift_m == pytest.approx(-0.015, abs=0.001)
    delta, _ = change(before, memory.terrain())
    assert np.nanmax(np.abs(delta)) < 0.002


def test_sampled_cells_are_the_same_cells_of_the_whole_map():
    memory, rng = Memory(), np.random.default_rng(1)
    shape = memory._z.shape
    empty = rng.random(shape) < 0.5
    memory._z[:] = np.where(empty, np.nan, rng.normal(size=shape))
    memory._held[:] = np.packbits(~empty, axis=1, bitorder="little")[:, 0]
    memory._var[:], memory._bias[:], memory._time[:] = rng.random((3, *shape))
    memory._seen[:], memory._withdrawn[:] = rng.integers(5, size=shape), rng.random(shape) < 0.5
    index = tuple(rng.integers(-400, 400, (2, 20, 30)))
    part, view = memory.sample(index), memory.terrain()
    assert set(np.unique(part["state"])) == {UNKNOWN, CURRENT, DISTURBED}
    assert list(part) == list(view)
    for key, whole in view.items():
        assert part[key].dtype == whole.dtype and part[key].shape == (20, 30)
        assert part[key].tobytes() == whole[index].tobytes()
    with pytest.raises(IndexError):
        memory.sample((np.array([0]), np.array([400])))


def packet(tick, *, taken=None, swing=0.0, **changes):
    time_s = max(tick - 1, 0) / 32
    taken = max(tick - 2, 0) // 2 * 2 / 32 if taken is None else taken
    depth = np.nan_to_num(cast(looking(swing)))
    return {
        "timestamp": np.array([time_s]),
        "joint": JOINT + [swing, 0, 0, 0],
        "track": np.zeros(2),
        "gyro": np.array([0.01, -0.02, 0.0]),
        "specific_force": np.array([0.1, 0.0, 9.81]),
        "depth_mm": np.rint(1000 * depth).astype(np.uint16),
        "depth_time_s": taken,
        "camera_matrix": MATRIX,
        "camera_pose": MOUNT,
    } | changes


def started():
    onboard = Onboard()
    for tick in range(20):
        onboard.update(packet(tick))
    assert onboard.start_s is not None
    return onboard


def test_each_exposure_is_used_once_with_the_joints_of_its_own_time():
    onboard = started()
    _, first = onboard.update(packet(20, swing=0.0))
    assert first.time_s == 18 / 32
    assert onboard.update(packet(21))[1] is None and onboard.refused["held"] > 0
    onboard.update(packet(22, taken=18 / 32, swing=0.3))
    _, delayed = onboard.update(packet(23, taken=20 / 32, swing=0.6))
    np.testing.assert_allclose(delayed.pose, looking(0.0), atol=1e-9)
    _, aligned = onboard.update(packet(24, taken=21 / 32, swing=0.6))
    np.testing.assert_allclose(aligned.pose, looking(0.3), atol=1e-9)


def test_a_future_stamp_does_not_block_later_exposures():
    onboard = started()
    assert onboard.update(packet(20, taken=10.0))[1] is None
    assert onboard.refused["unaligned"] == 1
    onboard.update(packet(21))
    assert onboard.update(packet(22))[1].time_s == 20 / 32


@pytest.mark.parametrize(
    ("changes", "reason"),
    (
        ({"taken": 40 / 32}, "unaligned"),
        ({"taken": 24 / 32, "timestamp": np.array([40 / 32])}, "stale"),
        ({"taken": 24 / 32, "track": np.array([0.5, 0.5])}, "moved"),
    ),
)
def test_unusable_exposures_are_refused(changes, reason):
    onboard = started()
    for tick in range(20, 25):
        onboard.update(packet(tick, taken=18 / 32))
    if reason == "moved":
        onboard.update(packet(25, taken=18 / 32, track=np.array([0.5, 0.5])))
        changes["taken"] = 24 / 32
    assert onboard.update(packet(26, **changes))[1] is None
    assert onboard.refused[reason] == 1


def test_measured_tilt_turns_the_camera():
    onboard = started()
    for tick in range(20, 52):
        gyro = np.array([0.01, -0.02 + np.radians(1), 0.0])
        force = np.array([0.1 - 9.81 * np.radians((tick - 19) / 32), 0, 9.81])
        _, exposure = onboard.update(packet(tick, gyro=gyro, specific_force=force))
        onboard_pose = exposure.pose if exposure else onboard_pose  # noqa: F821
    turn = onboard_pose[:, :3] @ looking()[:, :3].T
    assert np.degrees(np.arcsin(turn[0, 2])) == pytest.approx(1, abs=0.15)


def test_own_bucket_is_masked_and_open_ground_is_not():
    onboard = started()
    _, clear = onboard.update(packet(20))
    onboard = started()
    body = onboard._rig.data.body("bucket")
    onboard._rig._place(JOINT)
    centre = onboard._bucket.mean(axis=0) @ body.xmat.reshape(3, 3).T + body.xpos
    depth = cast(looking(), blocks=[(centre - 0.1, centre + 0.1)])
    image = np.rint(1000 * np.nan_to_num(depth)).astype(np.uint16)
    blocked = image != packet(20)["depth_mm"]
    _, exposure = onboard.update(packet(20, depth_mm=image))
    assert blocked.sum() > 20 and exposure.machine[blocked].all()
    assert clear.machine.mean() < 0.2


class Flat:
    base = {}

    def __init__(self, before, after):
        self.ground = {"before": before, "after": after}

    def world(self, height):
        axis = np.arange(4.0)
        x, y = np.meshgrid(axis, axis, indexing="ij")
        return np.stack([x, y, np.nan_to_num(height)], axis=-1)

    def sample(self, name, xy):
        return self.ground[name]


def seen(height, state=None):
    state = np.full((4, 4), CURRENT) if state is None else state
    small = np.full((4, 4), 1e-6)
    return {"height": height, "state": state, "variance": small, "sigma": small + 0.01}


def test_scoring_counts_unknown_missed_and_false_change():
    zero = np.zeros((4, 4))
    truth_after = zero.copy()
    truth_after[0] = -0.2
    estimate, state = truth_after.copy(), np.full((4, 4), CURRENT)
    estimate[0, 0], state[0, 1], estimate[1, 0] = 0.2, DISTURBED, 0.2
    state[3, 3], estimate[3, 3] = UNKNOWN, np.nan
    truth = Flat(zero, truth_after)
    views = {"before": seen(zero), "after": seen(estimate, state)}
    report = survey.evaluate(truth, views, np.ones((4, 4), bool))
    row = report["change"]
    assert row["compared_share"] == 14 / 16
    assert row["unknown_among_changed_share"] == 1 / 4
    assert row["missed_change_share"] == pytest.approx(1 / 3)
    assert row["undetected_change_share"] == 2 / 4
    assert row["false_change_share"] == pytest.approx(1 / 11)
    assert report["after"]["wrong_by_50mm_share"] == pytest.approx(2 / 14)
    assert report["goals"]["missed_change_share"] is False


def test_the_log_alone_repeats_the_estimate(tmp_path, monkeypatch):
    marks = {"before": 27, "away": 37, "after": 47}
    monkeypatch.setattr(survey, "checkpoints", lambda late=0: {k: late + marks[k] for k in marks})
    rows = [packet(tick) for tick in range(51)]
    log = {key: np.array([row[key] for row in rows]) for key in rows[0]}
    log |= {"velocity": np.zeros(51), "pressure": np.zeros(51), "exposure": np.arange(51)}
    log |= {"camera_time_s": log["depth_time_s"], "camera_matrix": MATRIX, "camera_pose": MOUNT}
    path = tmp_path / "observations.npz"
    np.savez(path, waited=3, **log)
    views, summary = survey.rebuild(path)
    again, _ = survey.rebuild(path)
    assert summary["waited_s"] == 3 / FPS
    assert summary["map_start_s"] is not None and set(views) == {"before", "away", "after"}
    for name in views:
        for key, value in views[name].items():
            np.testing.assert_array_equal(value, again[name][key])
    _, hidden = survey.rebuild(path, check="hidden")
    assert hidden["refused"]["held"] > summary["refused"]["held"]
    with pytest.raises(ValueError, match="Unknown check"):
        survey.rebuild(path, check="other")


@pytest.mark.parametrize("quiet", [11, 51])
def test_the_arm_waits_for_the_map_to_start(tmp_path, monkeypatch, quiet):
    class Shaking:
        def __init__(self, **_):
            self.tick, self.sent = 0, []

        def _packet(self):
            shake = self.tick % 2 if self.tick <= quiet else 0
            row = resting | {
                "timestamp": np.array([self.tick / FPS]),
                "specific_force": np.array([0, 0, 9.81 + shake]),
            }
            extra = {key: np.zeros(1) for key in ("velocity", "pressure", "camera_time_s")}
            return [row | extra | {"rgb": self.tick}]

        def reset(self, jobs, record):
            return self._packet()

        def step(self, actions):
            self.tick += 1
            self.sent.append(actions[0].copy())
            return self._packet()

        def finish(self):
            sent.extend(self.sent)

        def close(self):
            pass

        def save_inputs(self, path):
            path.touch()

    sent, resting = [], packet(0)
    monkeypatch.setattr(survey, "Trials", Shaking)
    job = survey.Scenario(42)
    survey.record(tmp_path / "cut", job, "cut")
    rows = survey.commands(job, "cut")
    waited = max(0, quiet + STILL_TICKS - FPS)
    np.testing.assert_array_equal(sent[:FPS], rows[:FPS])
    assert all((row == rows[0]).all() for row in sent[FPS : FPS + waited])
    np.testing.assert_array_equal(sent[FPS + waited :], rows[FPS:])
    with np.load(tmp_path / "cut" / "observations.npz") as data:
        assert data["waited"] == waited
        for name, tick in survey.checkpoints().items():
            assert data["rgb_" + name] == tick + waited


@pytest.mark.parametrize("case", survey.CASES)
def test_cases_share_the_timing_and_only_the_cut_reaches_the_ground(case):
    job = survey.Scenario(19)
    rows = survey.commands(job, case)
    cut = survey.commands(job, "cut")
    assert rows.shape == cut.shape == (survey.checkpoints()["after"], 6)
    onboard = Onboard()
    lowest = min(onboard.bucket(row[:4])[:, 2].min() for row in rows[::4])
    assert (lowest < 0) == (case == "cut")
    if case == "raised":
        assert lowest >= survey.CLEAR_M - 1e-6
        np.testing.assert_allclose(rows[:, 0], cut[:, 0], atol=1e-9)


def test_columns_split_and_average_like_the_whole_array_operations():
    random, many, cells = np.random.default_rng(3), 60_000, 160_000
    column = random.choice([7, 90, 91], many)
    small = random.random(many) < 0.8
    column[small] = random.integers(100, 9000, small.sum())
    z = np.round(random.normal(0, 0.4, many), 3)
    noise, bias = random.random((2, many))
    column[:50] = -1
    order = np.lexsort((z, column))
    order = order[column[order] >= 0]
    start = np.flatnonzero(np.r_[True, (np.diff(column[order]) != 0) | (np.diff(z[order]) > GAP)])
    size = np.diff(np.r_[start, len(order)])
    assert {1, 2, 5, 9} < set(size) and size.max() > 1000
    parts = np.empty(many, mapping.PART)
    head = np.full(cells, -1, np.int32)
    found = mapping.surfaces(
        column.astype(np.int32), z, noise, bias, GAP, head, np.empty(many, np.int32),
        np.empty(cells + 1, np.int64), np.empty((5, many)), parts,
    )  # fmt: skip
    parts = parts[:found]
    parts = parts[np.lexsort((parts["z"], parts["column"]))]
    np.testing.assert_array_equal(parts["column"], column[order][start])
    for name, value in (("z", z), ("noise", noise), ("bias", bias)):
        expected = np.add.reduceat(value[order], start) / size
        np.testing.assert_array_equal(parts[name], expected)
    assert (head == -1).all()


def test_the_settling_is_the_median_offset_of_the_places_that_agree():
    random, many = np.random.default_rng(4), 5001
    state, held = np.zeros((2, many), mapping.SURFACE), np.full(many, 3, np.uint8)
    parts, work = np.zeros(many, mapping.PART), np.empty(many)
    parts["column"], parts["z"] = np.arange(many), random.normal(0, 0.1, many)
    state["anchor"] = parts["z"] + random.normal(0.01, 0.03, (2, many))
    state["anchor"][random.random((2, many)) < 0.3] = np.nan
    for count in (many, many - 1, 900, 901, 60):
        offset = state["anchor"][:, :count] - parts["z"][:count]
        offset[~(np.abs(offset - 0.02) <= 0.05)] = np.inf
        near = np.abs(offset - 0.02).argmin(axis=0)
        offset = offset[near, np.arange(count)]
        offset = offset[np.isfinite(offset)]
        lift = mapping.settle(parts[:count], state, held, 0.02, 0.05, 200, work)
        assert lift == (np.median(offset) if len(offset) >= 200 else 0.02)


@pytest.mark.parametrize("lift", [0, 0.013])
def test_every_surface_the_camera_sees_through_is_found(lift):
    """The compiled search reads only the part of the map in view. The array form reads it all."""
    memory, random = Memory(), np.random.default_rng(6)
    shape = memory._z.shape
    empty = random.random(shape) < 0.6
    memory._z[:] = np.where(empty, np.nan, random.normal(0, 1.5, shape))
    memory._held[:] = np.packbits(~empty, axis=1, bitorder="little")[:, 0]
    memory._matched[:] = random.integers(16, size=len(empty))
    memory._span[:] = np.nanmin(memory._z), np.nanmax(memory._z)
    plan, focal = (HALF, CELL, 400, GAP), MATRIX[0, 0]
    for swing in (0, 0.7, -2.4):
        pose = looking(swing, lift)
        view = Exposure(0.0, cast(pose), None, MATRIX, pose)
        out, work = np.empty(empty.size, np.int64), np.empty((5, 1600))
        found = mapping.pierced(
            memory._cells, memory._held, memory._matched, memory._span, plan, view.depth,
            MATRIX, pose, 1.5 * range_noise(1.0, focal, 320), work, out,
        )  # fmt: skip
        assert found > 1000
        np.testing.assert_array_equal(
            np.sort(out[:found]), np.sort(memory._pierced(view, focal, 320))
        )


def test_too_close_to_call_falls_back_to_the_array_form(monkeypatch):
    memory, asked, exact = Memory(), [], Memory._pierced
    monkeypatch.setattr(Memory, "_pierced", lambda self, *a: asked.append(a) or exact(self, *a))
    look(memory, 0.0)
    assert not asked
    pose = np.column_stack([[[1, 0, 0], [0, -1, 0], [0, 0, -1]], [0.025, 0.025, 5.0]])
    matrix = np.array([[100.0, 0, 160], [0, 100, 90], [0, 0, 1]])
    memory.fuse(Exposure(1.0, np.full(SHAPE, np.nan), np.zeros(SHAPE, bool), matrix, pose))
    assert len(asked) == 1
