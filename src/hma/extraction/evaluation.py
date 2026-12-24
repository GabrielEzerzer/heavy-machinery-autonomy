"""Privileged audit of a finished extraction recording. Never imported by training."""

import json

import numpy as np

from hma.world.scenario import Scenario


def audit(archive):
    with np.load(archive) as data:
        config = json.loads(data["config"].item())
        summary = json.loads(data["w0_summary"].item())
        job = Scenario(**config["jobs"][0])
        dx = config["dx"]
        bed = job.bed(dx)
        remaining = bed.copy().ravel()
        cells, values, offsets = (data[f"w0_{key}"] for key in ("cells", "values", "offsets"))
        for start, end in zip(offsets[:-1], offsets[1:], strict=True):
            remaining[cells[start:end]] = values[start:end].sum(axis=1)
    change = remaining.reshape(bed.shape) - bed
    depth = np.maximum(0, -job._grade(dx))
    residual = np.maximum(depth + change, 0)
    requested = float(depth.sum() * dx**2)
    return dict(
        requested_m3=requested,
        residual_m3=float(residual.sum() * dx**2),
        overdig_m=float(np.maximum(-depth - change, 0)[depth > 0].max()),
        outside_m=float(abs(change[depth == 0]).max()),
        **{
            k: summary[k]
            for k in (
                "carried_kg",
                "airborne_kg",
                "spilled_kg",
                "cut_kg",
                "inspect_contact",
                "peak_tilt_rad",
                "longest_unsupported_s",
            )
        },
    )
