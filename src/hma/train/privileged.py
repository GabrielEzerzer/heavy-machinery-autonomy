"""The machine block a privileged propping controller is given: the drawn machine's delay, lag and
deadband per joint, then its sensor latency, each as its deviation from the nominal machine over
its draw range. The observation is the frames, then time to go, then the machine block."""

from __future__ import annotations

import numpy as np

from hma.hydraulics.params import NOMINAL, RANGES

PARTS = ("delay", "lag", "deadband", "sensor_latency")
CENTRES = [np.asarray(getattr(NOMINAL, name), float) for name in PARTS]
SPANS = [RANGES[name][1] - RANGES[name][0] for name in PARTS]
BLOCK = sum(centre.size for centre in CENTRES)
BLOCK_LOW = np.full(BLOCK, -1.0)
BLOCK_HIGH = np.full(BLOCK, 1.0)


def machine_block(machine) -> np.ndarray:
    return np.concatenate([((np.asarray(getattr(machine, name), float) - centre) / span).ravel()
                           for name, centre, span in zip(PARTS, CENTRES, SPANS, strict=True)])
