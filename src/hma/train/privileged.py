"""The machine block a privileged controller is given: every parameter the machine draw varies, as
its deviation from the nominal machine over its draw range, so the nominal machine reads zero. The
noise levels are left out: every drawn machine has the same ones."""

from __future__ import annotations

import numpy as np

from hma.hydraulics.circuit import ENGINE_POWER
from hma.hydraulics.params import (
    CURVE_SEGMENTS,
    HOLDING_PORTS,
    NOMINAL,
    PORT_RELIEF_TOLERANCE,
    RANGES,
    RELIEF_TOLERANCE,
)


def _span(name: str) -> float:
    lo, hi = RANGES[name]
    return hi - lo


def _curve_span() -> np.ndarray:
    lo, hi = RANGES["curve_weight"]
    k = np.arange(1, CURVE_SEGMENTS)
    rest = CURVE_SEGMENTS - k
    return k * hi / (k * hi + rest * lo) - k * lo / (k * lo + rest * hi)


PARTS = (
    ("delay", lambda m: m.delay, _span("delay")),
    ("lag", lambda m: m.lag, _span("lag")),
    ("deadband", lambda m: m.deadband, _span("deadband")),
    ("curve", lambda m: m.curve[:, 1:-1], _curve_span()),
    ("return_curve", lambda m: m.return_curve[1:-1], _span("return_shift")),
    ("gain", lambda m: m.gain, _span("gain")),
    ("spool_flow", lambda m: m.spool_flow, _span("spool_flow")),
    ("pump_flow", lambda m: m.pump_flow, _span("pump_flow")),
    ("power", lambda m: m.power, ENGINE_POWER * _span("power")),
    ("main_relief", lambda m: m.main_relief, RELIEF_TOLERANCE[1] - RELIEF_TOLERANCE[0]),
    ("swing_relief", lambda m: m.port_relief[0, 0], RELIEF_TOLERANCE[1] - RELIEF_TOLERANCE[0]),
    ("port_relief", lambda m: m.port_relief[1:],
     PORT_RELIEF_TOLERANCE[1] - PORT_RELIEF_TOLERANCE[0]),
    ("bulk_modulus", lambda m: m.bulk_modulus, _span("bulk_modulus")),
    ("swing_volume", lambda m: m.dead_volume[0], _span("swing_volume")),
    ("dead_volume", lambda m: m.dead_volume[1:], _span("dead_volume")),
    ("pump_volume", lambda m: m.pump_volume, _span("pump_volume")),
    ("motor_leakage", lambda m: m.leakage[0, 0], _span("motor_leakage")),
    ("leakage", lambda m: m.leakage[1:],
     np.where(HOLDING_PORTS[1:], _span("holding_leakage"), _span("spool_leakage"))),
    ("brake", lambda m: m.brake, _span("brake")),
    ("backlash", lambda m: m.backlash, _span("backlash")),
    ("seal_friction", lambda m: m.seal_friction, _span("seal_friction")),
    ("link_mass", lambda m: m.link_mass, _span("link_mass")),
    ("com_shift", lambda m: m.com_shift, RANGES["com_shift"][1]),
    ("counterweight", lambda m: m.counterweight, _span("counterweight")),
    ("sensor_latency", lambda m: m.sensor_latency, _span("sensor_latency")),
    ("pressure_offset", lambda m: m.pressure_offset, _span("pressure_offset")),
)
CENTRES = [np.asarray(pick(NOMINAL), float) for _, pick, _ in PARTS]
SIZES = [centre.size for centre in CENTRES]
BLOCK = sum(SIZES)
BLOCK_LOW = np.full(BLOCK, -1.0)
BLOCK_HIGH = np.full(BLOCK, 1.0)


def machine_block(machine) -> np.ndarray:
    return np.concatenate([((np.asarray(pick(machine), float) - centre) / span).ravel()
                           for (_, pick, span), centre in zip(PARTS, CENTRES, strict=True)])
