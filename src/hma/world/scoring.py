"""Privileged trench evaluation on an initially uncompacted bed. Keep out of observations."""

import sys

import numpy as np

VOLUME_TOLERANCE = 0.05
MAX_OFF_TARGET = 0.01
MIN_DELIVERY = 0.95
GRADE_TOLERANCE = 0.05
MIN_CUT_FRACTION = 0.75
EDGE_TOLERANCE = 0.002
EMPTY_KG = 0
MAX_CONTACT_M = 0.05
RULE_ID = "trench-v1"


def job_limits():
    return {
        "volume_tolerance": VOLUME_TOLERANCE,
        "max_off_target": MAX_OFF_TARGET,
        "min_delivery": MIN_DELIVERY,
        "grade_tolerance_m": GRADE_TOLERANCE,
        "min_cut_fraction": MIN_CUT_FRACTION,
        "edge_tolerance_m": EDGE_TOLERANCE,
    }


def rule():
    """Snapshot the trial completion rule. Change the ID when its logic changes."""
    return {
        "id": RULE_ID,
        "limits": {
            **job_limits(),
            "required_carried_kg": EMPTY_KG,
            "required_airborne_kg": EMPTY_KG,
            "max_contact_m": MAX_CONTACT_M,
        },
        "units": {
            "volume_tolerance": "fraction of requested volume",
            "max_off_target": "fraction of requested volume",
            "min_delivery": "fraction of requested mass",
            "grade_tolerance_m": "m",
            "min_cut_fraction": "fraction of requested depth",
            "edge_tolerance_m": "m",
            "required_carried_kg": "kg",
            "required_airborne_kg": "kg",
            "max_contact_m": "m",
        },
    }


def validate_rule(recorded):
    if (
        not isinstance(recorded, dict)
        or recorded.keys() != {"id", "limits", "units"}
        or not isinstance(recorded["id"], str)
        or not recorded["id"].strip()
        or not isinstance(recorded["limits"], dict)
        or not isinstance(recorded["units"], dict)
        or not recorded["limits"]
        or recorded["limits"].keys() != recorded["units"].keys()
        or (recorded["id"] == RULE_ID and recorded["limits"].keys() != rule()["limits"].keys())
        or any(
            type(v) not in (int, float) or not abs(v) <= sys.float_info.max
            for v in recorded["limits"].values()
        )
        or any(not isinstance(u, str) or not u.strip() for u in recorded["units"].values())
    ):
        raise ValueError("Invalid recorded scoring rule")


def comparison(recorded, current):
    status = "unknown" if recorded is None else "same" if recorded == current else "different"
    return dict(recorded=recorded, current=current, comparison=status)


def _finite(value, shape):
    a = np.asarray(value)
    if a.shape != shape or a.dtype.kind not in "iuf" or np.ma.is_masked(value):
        raise ValueError(f"Expected real values with shape {shape}")
    a = a.astype(float, copy=False)
    if not np.isfinite(a).all():
        raise ValueError("Expected finite values")
    return a


def score(
    initial, target, excavation, receiving, height, compaction, inventory, airborne, *, dx, density
):
    """Measure material in original bed volumes and grade at the actual surface.

    Illustrative limits relative to requested volume: 5% each missing and excess,
    1% unintended cuts plus misplaced fill, 95% net delivery. Require 75% of each
    requested depth within a 2 mm allowance at the bank edge, 50 mm local
    errors at most and an empty bucket and air.
    """
    shape = np.shape(initial)
    masks = (excavation, receiving)
    if len(shape) != 2 or any(
        not isinstance(m, np.ndarray)
        or m.dtype != bool
        or m.shape != shape
        or np.ma.is_masked(m)
        or not m.any()
        for m in masks
    ):
        raise ValueError("Expected two nonempty boolean masks matching the bed")
    initial, target, height, compaction = (
        _finite(a, shape) for a in (initial, target, height, compaction)
    )
    dx, density, airborne = (float(_finite(v, ())) for v in (dx, density, airborne))
    cut, held, spill, released = _finite(inventory, (4,))
    if dx <= 0 or density <= 0 or np.any((compaction < 0) | (compaction > 0.201)):
        raise ValueError("Invalid cell width, density or compaction")
    if min(cut, held, spill, released, airborne) < 0 or held > 0.45 * density + 1e-6:
        raise ValueError("Invalid soil inventory or bucket load")
    if (
        np.any(excavation & receiving)
        or np.any(target > initial)
        or np.any(target[~excavation] != initial[~excavation])
    ):
        raise ValueError("Expected disjoint zones and cuts only in the trench")

    area = dx * dx
    trench = target < initial
    depth = initial[trench] - target[trench]
    requested = depth.sum() * area
    if not 0 < requested * density < np.inf:
        raise ValueError("Expected a finite positive target mass")

    change = height - initial + compaction
    ground_error = change.sum() * area * density + held + airborne
    flow_error = cut - held - spill - released
    tolerance = max(0.1, 0.001 * cut)
    if airborne > spill + released + 1e-6 or max(abs(flow_error), abs(ground_error)) > tolerance:
        raise ValueError("Ground, bucket, flight and cumulative soil inventory disagree")

    grade = height - target
    grade_error = max(
        abs(grade[trench]).max(),
        -change[~trench].min(),
        change[~receiving].max(),
    )
    remaining = grade[trench] + compaction[trench]
    missing = np.maximum(remaining, 0).sum() * area
    overdig = -np.minimum(remaining, 0).sum() * area
    other_fill = np.maximum(change[~receiving], 0)
    off_target = (other_fill.sum() - np.minimum(change[~trench], 0).sum()) * area
    delivered = change[receiving].sum() * area * density
    excess = max(0, remaining.max(), other_fill.max())
    min_fraction = 1 - (remaining / depth).max()
    complete = (
        max(missing, overdig) <= VOLUME_TOLERANCE * requested
        and off_target <= MAX_OFF_TARGET * requested
        and delivered >= MIN_DELIVERY * requested * density
        and max(grade_error, excess) <= GRADE_TOLERANCE
        and np.all(remaining <= np.maximum(EDGE_TOLERANCE, (1 - MIN_CUT_FRACTION) * depth))
        and held == airborne == EMPTY_KG
    )
    metrics = dict(
        target_m3=requested,
        missing_m3=missing,
        overdig_m3=overdig,
        off_target_m3=off_target,
        other_fill_kg=other_fill.sum() * area * density,
        max_grade_error_m=grade_error,
        max_excess_soil_m=excess,
        min_cut_fraction=min_fraction,
        compaction_m3=compaction.sum() * area,
        delivered_kg=delivered,
        cut_kg=cut,
        carried_kg=held,
        spilled_kg=spill,
        released_kg=released,
        airborne_kg=airborne,
        mass_error_kg=ground_error,
        flow_error_kg=flow_error,
    )
    if not np.isfinite(list(metrics.values())).all():
        raise ValueError("Nonfinite earthwork measurements")
    return {"complete": bool(complete), **{k: float(v) for k, v in metrics.items()}}
