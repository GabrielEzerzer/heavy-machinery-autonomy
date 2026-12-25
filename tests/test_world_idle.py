"""A site skips the bucket's work only when that work would change nothing."""

import os

import mujoco as mj
import numpy as np
import pytest

pytest.importorskip("warp")

import warp as wp

from hma.world.articulation import articulated_model
from hma.world.idle import outline
from hma.world.scenario import Scenario
from hma.world.terrain import Terrain

DX = 0.1
TUCKED = np.radians([0.0, -55, 140, 98])
JOB = Scenario(7)


@pytest.fixture(scope="module")
def model():
    model = articulated_model(tracks=True, soil_dx=DX)
    model.opt.timestep = 1 / 256
    return model


@pytest.fixture(params=["cpu", "cuda:0"] if os.getenv("HMA_TEST_CUDA") == "1" else ["cpu"])
def device(request):
    return request.param


def _turn(a, b):
    """The rotation from b to a, as twice its vector part."""
    x, y, z, w = np.moveaxis(a, -1, 0)
    i, j, k, r = np.moveaxis(b * [-1, -1, -1, 1], -1, 0)
    level = w * i + x * r + y * k - z * j, w * j - x * k + y * r + z * i
    return 2 * np.stack([*level, w * k + x * j - y * i + z * r], -1)


def _motion(model, joints, base=None, hang=None):
    """Poses and velocities for rows of joint angles and [x, y, z, pitch] of the machine.

    hang moves the bucket alone by rows of [x, y, z], so that the machine can stay on its tracks.
    """
    joints = np.asarray(joints, float)
    base = np.zeros((len(joints), 4)) if base is None else np.asarray(base, float)
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, 0)
    start = data.qpos[:7].copy()
    start[2] -= 0.01
    bodies = [model.body(name).id for name in ("base", "bucket", "arm", "boom", "upper")]
    pose = np.empty((len(joints), 5, 7))
    for k, (row, (x, y, z, pitch)) in enumerate(zip(joints, base, strict=True)):
        data.qpos[:3] = start[:3] + [x, y, z]
        data.qpos[3:7] = [np.cos(pitch / 2), 0, np.sin(pitch / 2), 0]
        data.qpos[7:11] = row[:4]
        mj.mj_kinematics(model, data)
        pose[k, :, :3], pose[k, :, 3:] = data.xpos[bodies], data.xquat[bodies][:, [1, 2, 3, 0]]
    if hang is not None:
        pose[:, 1, :3] += hang
    velocity = np.zeros((len(joints), 2, 6))
    dt = model.opt.timestep
    velocity[1:, :, 3:] = np.diff(pose[:, :2, :3], axis=0) / dt
    velocity[1:, :, :3] = _turn(pose[1:, :2, 3:], pose[:-1, :2, 3:]) / dt
    return pose, velocity


def _state(terrain):
    """Everything the bucket's work can change that a later step or the host reads."""
    t, tool, air = terrain, terrain.tool, terrain.tool._flight
    arrays = dict(
        height=t.height, compaction=t.compaction, wrench=t.wrench, resistance=t.resistance,
        inventory=tool.inventory, subcells=tool._subcells, previous=tool._previous,
        advance=tool._advance, uneven=tool.uneven, airborne=air.airborne, live=air.live,
        particles=air.particles, flying=air.velocity, cursor=air.cursor, phase=air.phase,
        launch=air.launch, work=air.required_work, error=air.error, stored=t.shell.stored,
        has_stored=t.shell.bed.has_stored, loads=t.payload._loads, clock=t.slopes.clock,
        dirty=t.slopes._dirty_ceiling, ceiling=t.slopes.ceiling,
    )  # fmt: skip
    return {name: a.numpy().copy() for name, a in arrays.items()}


def _bytes(a):
    """The bytes of an array without the padding inside its structures."""
    return b"".join(_bytes(a[name]) for name in a.dtype.names) if a.dtype.names else a.tobytes()


class Pair:
    """The same machines on the same soil, with the guard and with all the work every step."""

    def __init__(self, model, soil, device, clearance=None):
        self.terrains = [Terrain(model, len(soil), DX, device) for _ in range(2)]
        for t in self.terrains:
            t.reset()
            t.height.assign(np.asarray(soil, np.float32))
        if clearance is not None:
            self.terrains[0].idle.clearance = clearance
        self.terrains[1].idle.look = lambda: None
        self.applied = [wp.zeros((len(soil), 20), dtype=float, device=device) for _ in range(4)]

    def step(self, pose, velocity):
        """Return which sites were idle and which arrays now differ."""
        states = []
        self.terrains[1].slopes.due.fill_(1)
        for t, v, f in zip(self.terrains, self.applied[:2], self.applied[2:], strict=True):
            t.pose.assign(pose)
            t.velocity.assign(velocity)
            f.zero_()
            t._contact(v, f)
            states.append(_state(t))
        guarded, full = states
        idle = self.terrains[0].idle.busy.numpy() == 0
        return idle, [k for k in full if _bytes(guarded[k]) != _bytes(full[k])]

    def run(self, *motions):
        """Follow one motion per site and require identical states after every step."""
        idle = []
        for k in range(len(motions[0][0])):
            now, differ = self.step(*(np.stack([m[i][k] for m in motions]) for i in range(2)))
            assert not differ, f"step {k}: {differ}"
            idle.append(now)
        return np.array(idle)

    def settle(self, *motions):
        """Hold the first pose until the reset soil has been looked over once."""
        held = [(np.repeat(p[:1], 12, axis=0), np.zeros((12, *v.shape[1:]))) for p, v in motions]
        assert self.run(*held)[-1].all()


def _flat():
    return np.zeros((round(20 / DX),) * 2, np.float32)


def _heaps(seed=3):
    """Heaps to 0.4 m all around, with steps too steep to stand."""
    x = (np.arange(round(20 / DX)) + 0.5) * DX - 10
    bed, rng = _flat(), np.random.default_rng(seed)
    for _ in range(25):
        cx, cy, wide, high = *rng.uniform(-7, 7, 2), rng.uniform(0.3, 1.2), rng.uniform(0.1, 0.4)
        far = np.hypot(x[:, None] - cx, x[None] - cy)
        bed = np.maximum(bed, np.where(far < wide, high, 0))
    bed[np.abs(x) < 2.6] *= np.abs(x)[None] > 1.8
    return bed.astype(np.float32)


def _dig():
    """Cut, lift and tip out a load eight times faster than the script, then tuck the arm."""
    rows = JOB.commands()
    lifted = rows[400]
    tipped = lifted.copy()
    tipped[3] = 0.6
    pour = np.linspace(lifted, tipped, 12)
    dig = np.concatenate([rows[235:345:2], rows[345:400:3], pour, np.tile(tipped, (110, 1))])[:, :4]
    away = np.linspace(tipped[:4], [tipped[0], *TUCKED[1:]], 60)
    return np.concatenate([dig, away, np.tile(away[-1], (40, 1))])


def _tuck(model, steps):
    ready = model.key_qpos[0, 7:11]
    share = np.clip(np.arange(steps) / 60, 0, 1)[:, None]
    return ready + share * (TUCKED - ready)


def test_digging_beside_driving_changes_nothing(model, device):
    dig = _dig()
    creep = np.zeros((len(dig), 4))
    creep[:, 0] = 0.0005 * np.arange(len(dig))
    travel = np.zeros((len(dig), 4))
    travel[:, 0] = 0.003 * np.arange(len(dig))
    pair = Pair(model, [JOB.bed(DX), _heaps()], device)
    idle = pair.run(_motion(model, dig, creep), _motion(model, _tuck(model, len(dig)), travel))
    cut, held, _, dumped = pair.terrains[1].tool.inventory.numpy()[0]
    assert cut > 200 and dumped > 50 and held == 0
    assert idle[-20:, 0].any() and not idle[:, 0].all()
    assert idle[:, 1].mean() > 0.8


def test_sites_restarted_at_different_steps_keep_their_own_slope_turns(model, device):
    bed = [_heaps(), _heaps(4)]
    pair = Pair(model, bed, device)
    still = _motion(model, TUCKED[None])
    for step in range(1, 12):
        if step == 4:
            for t in pair.terrains:
                t.reset(np.array([True, False]))
                t.height.assign(np.asarray(bed))
        behind = pair.terrains[0].height.numpy()[:, :60].copy()
        pair.run(still, still)
        moved = (pair.terrains[0].height.numpy()[:, :60] != behind).any(axis=(1, 2))
        assert moved.tolist() == [step == 11, step == 8]


def test_travel_with_a_load_is_never_idle(model, device):
    lifted = np.r_[JOB.commands()[400][0], TUCKED[1:3], np.radians(40)]
    base = np.zeros((40, 4))
    base[:, 0] = 0.004 * np.arange(40)
    pair = Pair(model, [_heaps()], device)
    for t in pair.terrains:
        t.tool.inventory.assign(np.array([[300.0, 300, 0, 0]]))
    assert not pair.run(_motion(model, np.tile(lifted, (40, 1)), base)).any()


def _placed(pose, points):
    turn = np.empty(9)
    mj.mju_quat2Mat(turn, pose[[6, 3, 4, 5]])
    return points @ turn.reshape(3, 3).T + pose[:3]


POINTS = dict(lip=(0.0, 1.23), heel=(-0.6, 0.6), side=(-0.3, 0.9))


def _lowered(model, part, joints):
    """A cone of soil under a part of the bucket, which comes down on its top."""
    joints = np.asarray(joints, float)
    pose, _ = _motion(model, [joints])
    steel = Terrain(model, 1, DX, "cpu").shell.points.numpy()
    x, z = POINTS[part]
    near = np.hypot(steel[:, 0] - x, steel[:, 2] - z) < 0.25
    if part == "side":
        near = steel[:, 1] > steel[:, 1].max() - 0.02
    points = _placed(pose[0, 1], steel[near])
    lowest = points[points[:, 2].argmin()]
    x = (np.arange(round(20 / DX)) + 0.5) * DX - 10
    i, j = (np.floor(lowest[:2] / DX) + round(10 / DX)).astype(int)
    far = np.hypot(x[:, None] - x[i], x[None] - x[j])
    bed = np.maximum(0.3 - 0.4 * far, 0).astype(np.float32)
    below = lowest[2] - _placed(pose[0, 1], steel)[:, 2].min()
    gap = np.r_[np.arange(below + 0.1, 0.05, -0.02), np.arange(0.05, -0.06, -0.001)]
    hang = np.zeros((len(gap), 3))
    hang[:, 2] = 0.3 - lowest[2] + gap
    return bed, _motion(model, np.tile(joints, (len(gap), 1)), hang=hang)


@pytest.mark.parametrize("part", POINTS)
@pytest.mark.parametrize("bucket", [47, 98, 130])
def test_a_bucket_lowered_slowly_onto_a_heap_is_noticed_in_time(model, device, part, bucket):
    bed, motion = _lowered(model, part, [*TUCKED[:3], np.radians(bucket)])
    pair = Pair(model, [bed], device)
    pose, velocity = motion
    back = [np.concatenate([a, a[::-1]]) for a in (pose, velocity)]
    pair.settle(motion)
    idle = pair.run(back)[:, 0]
    assert idle[:3].all() and not idle.all()


@pytest.mark.parametrize("leap", [0.0, 0.4])
def test_a_bucket_snatched_off_a_heap_finishes_what_it_began(model, device, leap):
    """The bucket leaps clear in one step, at each of eight steps to meet the whole slope clock."""
    bed, (pose, velocity) = _lowered(model, "heel", [*TUCKED[:3], np.radians(47)])
    clear, touching = pose[0, 1, 2], 20
    pose, velocity = pose[-60:], velocity[-60:]
    pair = Pair(model, [bed] * 8, device)
    motions = []
    for k in range(8):
        p, v = pose.copy(), velocity.copy()
        end = touching + k
        p[end:, 1, 2] = max(clear, p[end, 1, 2] + leap)
        v[end:, 1] = 0
        v[end, 1, 5] = (p[end, 1, 2] - p[end - 1, 1, 2]) / model.opt.timestep
        motions.append((p, v))
    idle = pair.run(*motions)
    assert not idle[touching - 1].any() and idle[-1].any()


def test_a_graze_of_one_step_is_finished(model, device):
    """The heel of a lone machine hops onto a heap for one step, at every step of the slope clock.

    Beside a busy site, the work done there would also finish the graze here.
    """
    bed, (pose, _) = _lowered(model, "heel", [*TUCKED[:3], np.radians(47)])
    clear, touching = pose[-90], pose[-50]
    hops = 5 + 17 * np.arange(8)
    p = np.repeat(clear[None], hops[-1] + 12, axis=0)
    v = np.zeros((len(p), 2, 6))
    p[hops] = touching
    v[1:, 1, 3:] = np.diff(p[:, 1, :3], axis=0) / model.opt.timestep
    pair = Pair(model, [bed], device)
    pair.settle((p, v))
    idle = pair.run((p, v))[:, 0]
    assert not idle[hops].any() and idle[hops - 1].all() and idle[-1]


def test_a_looser_guard_would_be_caught(model):
    bed, (pose, velocity) = _lowered(model, "lip", [*TUCKED[:3], np.radians(47)])
    pair = Pair(model, [bed], "cpu", clearance=-0.02)
    pair.settle((pose, velocity))
    assert any(pair.step(p[None], v[None])[1] for p, v in zip(pose, velocity, strict=True))


def test_a_machine_that_rolls_forward_onto_its_bucket(model, device):
    steps = 160
    base = np.zeros((steps, 4))
    base[:, 3] = np.linspace(0, np.radians(25), steps)
    joints = np.radians([0.0, -45, 123, 72])
    pair = Pair(model, [_flat()], device)
    motion = _motion(model, np.tile(joints, (steps, 1)), base)
    pair.settle(motion)
    idle = pair.run(motion)[:, 0]
    assert idle[:20].all() and not idle[-1]


@pytest.mark.parametrize("roll", [-0.04, 0.04])
def test_a_lip_that_rises_as_it_rolls_is_not_skipped(model, device, roll):
    """The cut looks one cell ahead from the old height of the lip with its new sideways tilt."""
    pose, velocity = _motion(model, np.radians([[0.0, -25, 147, -31]] * 2))
    pair = Pair(model, [_flat()], device)
    steel, lip = outline(pair.terrains[0].shell.points.numpy()), np.array([0, 0, 1.23])
    x, y, z, w = pose[1, 1, 3:]
    s, c = np.sin(roll / 2), np.cos(roll / 2)
    pose[1, 1, 3:] = [c * x + s * w, c * y - s * z, c * z + s * y, c * w - s * x]
    for k in range(2):
        pose[k, 1, 2] -= _placed(pose[k, 1], steel)[:, 2].min() - 0.0101
    pose[1, 1, :2] += (_placed(pose[0, 1], lip) - _placed(pose[1, 1], lip))[:2] + [0.019, 0]
    velocity[1, 1] = [roll, 0, 0, *(pose[1, 1, :3] - pose[0, 1, :3])]
    velocity[1, 1] /= model.opt.timestep
    pair.settle((pose, velocity))
    assert pair.run((pose, velocity))[:, 0].tolist() == [True, False]


def test_a_cut_remembers_the_soil_it_leaves_standing_inside_a_cell(model, device):
    joints = JOB.commands()[300][:4]
    pose, _ = _motion(model, [joints])
    down = np.zeros((40, 3))
    tip = _placed(pose[0, 1], np.array([0, 0, 1.23]))
    down[:, 0] = np.linspace(0, -0.06, 40)
    down[:, 2] = np.linspace(0.3, -0.25, 40) - tip[2]
    pair = Pair(model, [_flat()], device)
    pair.run(_motion(model, np.tile(joints, (40, 1)), hang=down))
    tool = pair.terrains[0].tool
    heights = tool._subcells.numpy()[0]
    standing = (heights[..., :-1].max(-1) - heights[..., -1]).max()
    assert tool.uneven.numpy()[0] >= standing > 0.03


def test_soil_standing_inside_a_cell_is_met_in_time(model, device):
    """Half of every cell stands 0.1 m above the mean height of the cell."""
    _, motion = _lowered(model, "lip", [*TUCKED[:3], np.radians(47)])
    motion[0][:, :, 2] -= 0.2 * (np.arange(5) == 1)
    pair = Pair(model, [_flat()], device)
    pair.settle(motion)
    for t in pair.terrains:
        heights = t.tool._subcells.numpy()
        heights[..., :8], heights[..., 8:16] = -0.1, 0.1
        t.tool._subcells.assign(heights)
        t.tool.uneven.fill_(0.1)
    idle = pair.run(motion)[:, 0]
    assert idle[0] and not idle[-1]


@pytest.mark.parametrize("value", [np.nan, np.inf])
@pytest.mark.parametrize("name", ["height", "compaction"])
def test_soil_that_is_not_a_number_is_never_skipped(model, name, value):
    pair = Pair(model, [_flat()], "cpu")
    pose, velocity = _motion(model, [TUCKED])
    pair.settle((pose, velocity))
    i, j = (np.floor(pose[0, 1, :2] / DX) + round(10 / DX)).astype(int)
    values = getattr(pair.terrains[0], name).numpy()
    values[0, i, j] = value
    pair.terrains[0].pose.assign(pose)
    pair.terrains[0].velocity.assign(velocity)
    pair.terrains[0].idle.look()
    assert pair.terrains[0].idle.busy.numpy()[0] == 1
