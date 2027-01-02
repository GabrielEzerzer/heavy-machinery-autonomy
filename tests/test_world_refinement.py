"""Spatial checks for prescribed sweeps on the same physical patch."""

import json

import numpy as np
import pytest

from hma.world.articulation import articulated_model

pytest.importorskip("warp")


def test_cell_averages_preserve_the_width_and_position_of_the_wall():
    from hma.world.refinement import _trench

    for dx in (0.1, 0.05, 0.025, 0.0125):
        h = _trench(dx, round(4 / dx), (0, 0.009), np.array([0, 1]))
        np.testing.assert_allclose(h.sum(axis=1) * dx, -0.18)
        assert h[0, round(2.5 / dx)] == pytest.approx(-0.18 * 0.009 / dx)
        side = np.array([1, 1]) / np.sqrt(2)
        h = _trench(dx, round(4 / dx), -0.5 * side, side)
        assert h[0, -1] == pytest.approx(-0.09)


def test_offset_wall_keeps_its_position_inside_a_column():
    from hma.world.refinement import _bed, _cells, _trench, _wall
    from hma.world.shell import Shell

    model = articulated_model(tracks=True, soil_dx=0.025)
    offset = (0.017, -0.022)
    side = np.array([0, 1])
    for dx in (0.1, 0.05):
        bed = Shell(model, 1, dx, 1 / 256, "cpu").bed
        (height, *_), _, _ = _bed(dx, 0)
        n = len(height.numpy()[0])
        _wall(height, bed, offset, side, None)
        cells, width = _cells(height, bed)
        np.testing.assert_allclose(cells, _trench(width, len(cells), offset, side), atol=1e-7)
        np.testing.assert_allclose(height.numpy()[0], _trench(dx, n, offset, side), atol=1e-7)
        assert bed.uneven.numpy()[0] > 0
        _wall(height, bed, offset, side, dx)
        steps, _ = _cells(height, bed)
        np.testing.assert_allclose(steps, _trench(dx, n, offset, side).repeat(4, 0).repeat(4, 1))
        assert not np.array_equal(cells, steps)


def test_rotated_draw_and_deeper_retrace_match_prism_mass_and_pay_for_pickup():
    from hma.world.refinement import _compare, draw

    rows = list(draw(0.05, yaw=30, offset=(0.017, -0.009)))
    for row, expected in zip(rows, (68, 95.2), strict=True):
        assert row["load_kg"] == pytest.approx(expected, rel=0.01)
        assert row["mass_error_kg"] < 1e-5
        assert row["work_j"] > row["lift_j"] > 0
        assert _compare(row, row)[1] == []
        assert _compare({**row, "expected_kg": 0}, row)[1] == ["prism mass"]


def test_wall_and_reversal_clear_both_cheeks_at_every_substep():
    from hma.world.refinement import _compare, sweep

    model = articulated_model(tracks=True, soil_dx=0.025)
    push, repeat, reverse = sweep(model, 0.025)
    for row in (push, repeat, reverse):
        assert 0 < row["interpolated_mm"] < 50
        assert row["interpolated_over_50_cm2"] == 0
        assert row["work_j"] > row["rise_j"] > 0
        assert row["mass_error_kg"] < 1e-5
        result, failures = _compare(row, row)
        assert failures == []
        json.dumps(result, allow_nan=False)
    assert 0 < repeat["moved_kg"] < min(push["moved_kg"], reverse["moved_kg"])
    assert push["nearest_mm"] > push["interpolated_mm"]
    for key, value, flag in (
        ("interpolated_mm", 51, "interpolated overlap"),
        ("mass_error_kg", 1, "mass balance"),
        ("unpaid_j", 1, "unpaid lift"),
        ("moved_kg", 0, "moved_kg"),
        ("work_j", 0, "work_j"),
        ("peak_force_n", 0, "peak_force_n"),
    ):
        assert _compare({**push, key: value}, push)[1] == [flag]


def test_steel_work_on_flat_ground_matches_the_finest_grid():
    from hma.world.refinement import sweep

    model = articulated_model(tracks=True, soil_dx=0.025)
    passes = sweep(model, 0.025, trench=False)
    assert [row["work_j"] for row in passes] == pytest.approx([1819, 1119, 1896], rel=0.025)


def test_wide_cells_push_a_wall_as_their_contact_cells_do():
    from hma.world.refinement import sweep

    model = articulated_model(tracks=True, soil_dx=0.025)
    fine, wide = (next(sweep(model, dx)) for dx in (0.025, 0.1))
    for key in ("moved_kg", "work_j", "rise_j", "peak_force_n", "interpolated_mm"):
        assert wide[key] == pytest.approx(fine[key], rel=0.02)
