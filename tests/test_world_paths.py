"""Fixed bucket paths through coupled soil, checked against the terrain that machines dig."""

import numpy as np
import pytest

from hma.world.articulation import articulated_model

wp = pytest.importorskip("warp")

HZ = 256


@pytest.fixture(scope="module")
def model():
    return articulated_model(tracks=True, soil_dx=0.1)


def test_soil_changes_exactly_as_it_does_under_a_machine(model):
    from hma.world.paths import Bed, twists, written
    from hma.world.terrain import Terrain

    model.opt.timestep = 1 / HZ
    pose, ends = written("push", HZ, offset=(0.017, -0.009), yaw=30)
    entry, turn = ends[0][1], ends[1][1]
    pose = np.vstack([pose[entry - 64 : entry + 64], pose[turn : turn + 192 : 2]])
    pose = np.vstack([pose, pose[-1] + np.linspace(0, 1, 96)[:, None] * [0, 0.2, 0.4, 0, 0, 0, 0]])
    bed, terrain = Bed(model, 0.1, HZ, size=20), Terrain(model, 1, 0.1, "cpu")
    still = wp.zeros((1, model.nv), dtype=float, device="cpu")
    terrain.velocity.zero_()
    terrain.pose.numpy()[0] = 0, 0, 9, 0, 0, 0, 1
    for p, twist in zip(pose, twists(pose, HZ), strict=True):
        bed.step(p, twist)
        terrain.pose.numpy()[0, 1], terrain.velocity.numpy()[0, 1] = p, twist
        terrain._contact(still, wp.zeros_like(still))
        np.testing.assert_array_equal(bed.wrench.numpy()[0, 1], terrain.wrench.numpy()[0, 1])
    for ours, whole in ((bed.height, terrain.height), (bed.compaction, terrain.compaction)):
        np.testing.assert_array_equal(ours.numpy()[0], whole.numpy()[0])
    inventory = bed.tool.inventory.numpy()[0]
    np.testing.assert_array_equal(inventory, terrain.tool.inventory.numpy()[0])
    assert inventory[0] > 50
    kg = bed.soil.density * 0.1**2
    air = bed.tool.airborne.numpy()[0]
    assert bed.blocks().sum() * kg + inventory[1] + air == pytest.approx(0, abs=1e-3)


def test_written_paths_keep_their_place_and_speed_at_every_rate():
    from hma.world.paths import PATHS, _turned, twists, written

    for name in PATHS:
        coarse, ends = written(name, HZ, offset=(0.2, -0.1), yaw=30)
        fine, finer_ends = written(name, 4 * HZ, offset=(0.2, -0.1), yaw=30)
        np.testing.assert_allclose(fine[::4], coarse, atol=1e-12)
        assert [(stage, 4 * end) for stage, end in ends] == finer_ends
        twist = twists(coarse, HZ)
        tip = np.array([0, 0, 1.23])
        lip = np.array([p[:3] + _turned(p[3:], tip) for p in coarse])
        moved = twist[1:, 3:] + np.cross(twist[1:, :3], lip[1:] - coarse[1:, :3])
        np.testing.assert_allclose(moved, np.diff(lip, axis=0) * HZ, atol=0.01)
    _, start, end = [end for _, end in written("load", HZ)[1]][:3]
    level = written("load", HZ)[0][start : end + 1]
    np.testing.assert_allclose(np.ptp(level[:, 2:], axis=0), 0, atol=1e-12)


def test_comparison_reports_each_quantity_and_the_mass_balance():
    from hma.world.paths import LIMITS, compare, control

    row = dict.fromkeys(LIMITS, 100.0) | {
        "stage": "carry",
        "mass_error_kg": 0.0,
        "ground": np.array([[0.1, 0.0]]),
    }
    trace = np.zeros((3, 2))
    assert compare(([row], trace), ([row], trace))[1] == []
    for key, limit in LIMITS.items():
        for change, failures in ((limit - 0.01, []), (limit + 0.01, [f"carry {key}"])):
            changed = {**row, key: 100 * (1 - change)}
            assert compare(([changed], trace), ([row], trace))[1] == failures
    assert compare(([{**row, "mass_error_kg": 1.0}], trace), ([row], trace))[1] == [
        "carry mass balance"
    ]
    moved = {**row, "ground": np.array([[0.13, 0.0]])}
    result, _ = compare(([moved], trace + [0, 2]), ([row], trace))
    assert result["rows"][0]["ground_rms_mm"] == pytest.approx(30)
    assert (result["cut_gap_kg"], result["held_gap_kg"]) == (0, 2)
    level = {**row, "ground": np.zeros((1, 2))}
    assert compare(([level], trace), ([level], trace))[0]["rows"][0]["ground_rms_mm"] == 0
    empty = {**row, **dict.fromkeys(LIMITS, 0.0)}
    stuck = {**empty, "held_kg": 5.0}
    assert compare(([row, stuck], trace), ([row, empty], trace))[1] == ["carry held_kg"]
    assert compare(([row], trace + [0, 11]), ([row], trace))[1] == ["held_kg timing"]
    assert control({"rows": [row]}, [{**row, "held_kg": 99.5}]) == []
    assert control({"rows": [row]}, [{**row, "held_kg": 98.0}]) == [
        "carry held_kg differs from the machine"
    ]
