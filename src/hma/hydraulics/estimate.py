"""Estimates what the told base is told about a machine from the calibration routine's sensed
readings alone: per function the dead zone, lead time and valve curve, the sensor latency, the
pressure offsets and the track dead band. Nothing here reads the drawn machine."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from hma.hydraulics.circuit import (
    AREA,
    JOINT_SIGN,
    OUTLET_DROP,
    REGENERATING,
    TANK_PRESSURE,
    full_speed,
    valve_opening,
)
from hma.machine.model import TIMESTEP

SWING = 0
CYLINDERS = (1, 2, 3)
KNOTS = 4
REST = 0.5
QUIET = (0.1, 0.45)
TANK_LIMIT = 1.0e6
TANK_SPREAD = 0.15e6
ONSET_RISE = 0.3e6
ONSET_RUN = 3
LAGS = np.arange(0.08, 0.45, 0.005)
DEADBANDS = np.arange(0.0, 0.3, 0.0005)
LATENCIES = np.arange(0.0, 0.3, TIMESTEP)
BANDS = np.arange(0.0, 0.3, 0.0005)
BELT_STEPS = (0, 4, 8)
TAUS = (0.004, 0.008, 0.015, 0.03)
PUSH_TAUS = (0.015, 0.03, 0.06, 0.12)
REACH = 0.1
RAMP = 0.02
PASSES = 3
SMOOTH = 21
PUSH_SHARE = 0.05
FIRST_SEGMENT = 0.2


@dataclass(frozen=True)
class Move:
    kind: str
    joint: int
    commands: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray
    pressures: np.ndarray
    gyro: np.ndarray


@dataclass(frozen=True)
class Readings:
    moves: tuple[Move, ...]

    def of(self, kind: str, joint: int | None = None) -> list[Move]:
        return [m for m in self.moves if m.kind == kind and (joint is None or m.joint == joint)]


@dataclass(frozen=True)
class Estimate:
    delay: np.ndarray
    lag: np.ndarray
    deadband: np.ndarray
    area: np.ndarray
    spool_flow: np.ndarray
    sensor_latency: float
    pressure_offset: np.ndarray
    band: np.ndarray


def _quiet(move: Move) -> slice:
    return slice(int(QUIET[0] / TIMESTEP), int(QUIET[1] / TIMESTEP))


def offsets(readings: Readings) -> np.ndarray:
    levels = np.array([np.median(m.pressures[_quiet(m)], axis=0) for m in readings.moves])
    tank = levels < TANK_LIMIT
    found = np.zeros(levels.shape[1:])
    for j, c in np.ndindex(found.shape):
        if tank[:, j, c].any():
            level = levels[:, j, c]
            found[j, c] = np.median(level[level < level.min() + TANK_SPREAD]) - TANK_PRESSURE
    return found


def _yaw(move: Move) -> np.ndarray:
    return np.repeat(move.gyro[:, 2], len(move.commands) // len(move.gyro))


def gyro_bias(readings: Readings) -> float:
    return float(np.median(np.concatenate([_yaw(m)[_quiet(m)] for m in readings.moves])))


def latency(move: Move, bias: float) -> float:
    angle = np.cumsum(_yaw(move) - bias) * TIMESTEP
    seen = move.positions[:, SWING]
    best, found = np.inf, 0.0
    for late in LATENCIES:
        k = int(round(late / TIMESTEP))
        a, b = seen[k:], angle[:len(angle) - k]
        gap = a - b
        err = float(((gap - gap.mean()) ** 2).sum()) / len(gap)
        if err < best:
            best, found = err, late
    return found


def _spool_ramp(rate: float, top: float, lag: float, horizon: float) -> tuple:
    t = np.arange(0.0, horizon, TIMESTEP)
    x = rate * np.minimum(t, top / rate)
    alpha = 1.0 - np.exp(-TIMESTEP / lag)
    y = _lag_filter(x, alpha)
    return t, y


@njit(cache=True)
def _lag_filter(x, alpha):
    y = np.empty_like(x)
    v = 0.0
    for i in range(len(x)):
        v += alpha * (x[i] - v)
        y[i] = v
    return y


def onset(move: Move) -> tuple[float, float, float]:
    u = move.commands[:, move.joint]
    sign = np.sign(u[np.argmax(np.abs(u))])
    inlet = 0 if sign * JOINT_SIGN[move.joint] > 0 else 1
    p = move.pressures[:, move.joint]
    rise = p[:, inlet] - p[:, 1 - inlet]
    rise = rise - rise[_quiet(move)].mean()
    over = rise > ONSET_RISE
    run = np.ones(len(over) - ONSET_RUN + 1, bool)
    for k in range(ONSET_RUN):
        run &= over[k:len(over) - ONSET_RUN + 1 + k]
    start = int(np.argmax(np.abs(u) > 0))
    top = float(np.abs(u).max())
    rate = float(np.abs(u[start + 1]) - np.abs(u[start])) / TIMESTEP if start + 1 < len(u) else 0
    return (int(np.argmax(run)) - start) * TIMESTEP, rate, top


def fit_onsets(found: list[tuple[float, float, float]], late: float) -> tuple[float, float, float]:
    best = (np.inf, 0.0, LAGS[0], 0.0)
    times = np.array([t for t, _, _ in found]) - late
    for lag in LAGS:
        reach = []
        for _, rate, top in found:
            t, y = _spool_ramp(rate, top, lag, top / rate + 3.0)
            reach.append(np.interp(DEADBANDS, y, t))
        reach = np.array(reach)
        delay = np.maximum((times[:, None] - reach).mean(0), 0.0)
        err = ((times[:, None] - reach - delay) ** 2).sum(0)
        k = int(np.argmin(err))
        if err[k] < best[0]:
            best = (err[k], float(delay[k]), float(lag), float(DEADBANDS[k]))
    return best[1], best[2], best[3]


@njit(cache=True)
def _solve(a, b):
    n = len(b)
    m = a.copy()
    x = b.copy()
    for i in range(n):
        for k in range(i + 1, n):
            r = m[k, i] / m[i, i]
            for j in range(i, n):
                m[k, j] -= r * m[i, j]
            x[k] -= r * x[i]
    for i in range(n - 1, -1, -1):
        s = x[i]
        for j in range(i + 1, n):
            s -= m[i, j] * x[j]
        x[i] = s / m[i, i]
    return x


@njit(cache=True)
def _curve_fit(command, starts, steps, alpha, deadband, tau, share, unit, coef):
    xtx = np.zeros((KNOTS, KNOTS))
    xty = np.zeros(KNOTS)
    yy = 0.0
    reach = 0.0
    for k in range(len(starts) - 1):
        a, b = starts[k], starts[k + 1]
        spool = 0.0
        f = np.zeros(KNOTS)
        h = np.zeros(KNOTS)
        for i in range(a, b):
            src = command[i - steps] if i - steps >= a else 0.0
            spool += alpha * (src - spool)
            travel = min(max((abs(spool) - deadband) / (1.0 - deadband), 0.0), 1.0)
            for m in range(KNOTS):
                v = (travel - 0.25 * m) / 0.25
                if m < KNOTS - 1:
                    v = min(v, (0.25 * (m + 2) - travel) / 0.25)
                h[m] = max(v, 0.0)
            for m in range(KNOTS):
                f[m] += tau * (h[m] - f[m])
            if unit[i] > 0.0:
                reach = max(reach, travel)
            y = share[i]
            for p in range(KNOTS):
                xp = f[p] * unit[i]
                xty[p] += xp * y
                for q in range(KNOTS):
                    xtx[p, q] += xp * f[q] * unit[i]
            yy += y * y
    for p in range(KNOTS):
        xtx[p, p] += 1e-6
    c = _solve(xtx, xty)
    coef[:] = c
    r = yy
    for p in range(KNOTS):
        r -= 2.0 * c[p] * xty[p]
        for q in range(KNOTS):
            r += c[p] * xtx[p, q] * c[q]
    short = FIRST_SEGMENT * c[1] - c[0]
    if short > 0.0:
        r += 1e3 * short * short * yy
    return r, reach


def _series(moves: list[Move], joint: int, late: float, offset: np.ndarray,
            bias: float | None, use: str, flow: float = 1.0) -> tuple:
    k = int(round(late / TIMESTEP))
    command, target, unit, starts = [], [], [], [0]
    for m in moves:
        u = m.commands[:, joint]
        n = len(u) - k
        q, p = m.positions[k:], m.pressures[k:] - offset
        sign = np.sign(u[np.argmax(np.abs(u))])
        speed = m.velocities[k:, joint] if bias is None else _yaw(m)[:n] - bias
        top = np.array([full_speed(row, np.full(len(row), sign))[joint] for row in q])
        extend = sign * JOINT_SIGN[joint] > 0
        d, inlet = (0, 0) if extend else (1, 1)
        p_in, p_out = p[:, joint, inlet], p[:, joint, 1 - inlet]
        share = speed * sign / top
        smooth = np.convolve(share, np.ones(SMOOTH) / SMOOTH, "same")
        overrun = (p_out > TANK_PRESSURE) & (p_out * AREA[joint, 1 - inlet]
                                             > p_in * AREA[joint, inlet])
        if use == "push":
            keep = ~overrun & (smooth > PUSH_SHARE)
            seen = np.zeros(n)
            for i in np.flatnonzero(keep):
                v = np.zeros(len(q[i]))
                v[joint] = smooth[i] * sign * top[i]
                flows = np.ones(len(q[i]))
                flows[joint] = flow
                seen[i] = valve_opening(q[i], v, p[i], RAMP, flows)[joint]
            target.append(seen * keep)
            unit.append(keep.astype(float))
        else:
            outlet = (np.sqrt(np.maximum(p_out - TANK_PRESSURE, 0.0) / OUTLET_DROP[d, joint])
                      + REGENERATING[d, joint] * np.sqrt(np.maximum(p_out - p_in, 0.0)))
            keep = overrun if use == "overrun" else np.ones(n, bool)
            target.append(share * keep)
            unit.append(outlet * keep)
        command.append(np.abs(u[:n]))
        starts.append(starts[-1] + n)
    return np.concatenate(command), np.array(starts), np.concatenate(target), np.concatenate(unit)


def _search(series, steps_grid, lags, deadbands, taus):
    coef = np.zeros(KNOTS)
    best = (np.inf,)
    command, starts, share, unit = series
    for steps in steps_grid:
        for lag in lags:
            alpha = 1.0 - np.exp(-TIMESTEP / lag)
            for deadband in deadbands:
                for tau in taus:
                    r, reach = _curve_fit(command, starts, int(steps), alpha, deadband,
                                          1.0 - np.exp(-TIMESTEP / tau), share, unit, coef)
                    if r < best[0]:
                        best = (r, int(steps), float(lag), float(deadband), tau, coef.copy(),
                                reach)
    return best


def fit_curve(series, delay: float, lag: float, deadband: float, taus=TAUS) -> tuple:
    steps = int(round(delay / TIMESTEP))
    return _search(series, [steps], [lag], [deadband], taus)


def fit_joint(series) -> tuple:
    best = _search(series, range(0, 130, 8), np.arange(0.1, 0.41, 0.075),
                   np.arange(0.0, 0.3, 0.0125), (0.008,))
    _, steps, lag, deadband, _, _, _ = best
    best = _search(series, range(max(steps - 8, 0), steps + 9, 2),
                   np.arange(max(lag - 0.06, 0.05), lag + 0.061, 0.015),
                   np.arange(max(deadband - 0.015, 0.0), deadband + 0.0151, 0.0015), TAUS)
    _, steps, lag, deadband, tau, _, _ = best
    return _search(series, range(max(steps - 2, 0), steps + 3),
                   np.arange(max(lag - 0.015, 0.05), lag + 0.016, 0.005),
                   np.arange(max(deadband - 0.002, 0.0), deadband + 0.0021, 0.0005), (tau,))


def _extend(values: np.ndarray, reach: float) -> np.ndarray:
    values = values.copy()
    seen = int(np.clip(np.floor((reach + REACH) * KNOTS), 2, KNOTS))
    for k in range(seen + 1, KNOTS + 1):
        values[k] = values[k - 1] + (values[k - 1] - values[k - 2])
    return values


def curve(product: tuple, pushed: tuple) -> tuple[np.ndarray, float]:
    flow = np.r_[0.0, product[0]]
    area = np.r_[0.0, pushed[0]]
    both = [k for k in (2, 3) if 0.25 * k <= min(product[1], pushed[1]) + 0.05]
    spool_flow = float(np.mean([flow[k] / area[k] for k in both or [2]]))
    values = _extend(area, pushed[1])
    values[1] = flow[1] / spool_flow
    values[2] = 0.5 * (values[2] + flow[2] / spool_flow)
    values = np.maximum.accumulate(np.maximum(values, 0.0)) + np.arange(KNOTS + 1) * 1e-6
    return values, spool_flow


def _belt_misfit(move: Move, bias: float, steps: int) -> np.ndarray:
    c = np.abs(move.commands[:, 4 + move.joint])
    yaw = move.gyro[:, 2] - bias
    yaw = yaw * np.sign(yaw.sum())
    per = len(c) // len(yaw)
    keep = np.arange(len(yaw)) <= np.flatnonzero(c)[-1] // per
    late = np.r_[np.zeros(steps), c[:len(c) - steps]]
    opened = np.maximum(late[None, :] - BANDS[:, None], 0.0)
    opened = opened.reshape(len(BANDS), len(yaw), per).mean(axis=2)[:, keep]
    yaw = yaw[keep]
    gain = opened @ yaw / np.maximum((opened * opened).sum(axis=1), 1e-12)
    misfit = ((yaw[None] - gain[:, None] * opened) ** 2).sum(axis=1)
    misfit[gain <= 0.0] = np.inf
    return misfit


def band(moves: list[Move], bias: float) -> float:
    misfit = np.min([sum(_belt_misfit(m, bias, steps) for m in moves) for steps in BELT_STEPS],
                    axis=0)
    return float(BANDS[np.argmin(misfit)])


def estimate(readings: Readings) -> Estimate:
    offset = offsets(readings)
    bias = gyro_bias(readings)
    late = latency(readings.of("stairs")[0], bias)
    delay, lag, deadband = np.zeros(4), np.zeros(4), np.zeros(4)
    area, spool_flow = np.zeros((4, KNOTS + 1)), np.ones(4)
    found = [onset(m) for m in readings.of("onset", SWING)]
    delay[SWING], lag[SWING], deadband[SWING] = fit_onsets(found, late)
    stairs = readings.of("stairs")
    told = (delay[SWING], lag[SWING], deadband[SWING])
    product = fit_curve(_series(stairs, SWING, late, offset, bias, "overrun"), *told)
    pushed = fit_curve(_series(stairs, SWING, late, offset, bias, "push"), *told, PUSH_TAUS)
    area[SWING], spool_flow[SWING] = curve((product[5], product[6]), (pushed[5], pushed[6]))
    for j in CYLINDERS:
        fit = fit_joint(_series(readings.of("overrun", j), j, late, offset, None, "all"))
        _, steps, lag[j], deadband[j], _, coef, reach = fit
        delay[j] = steps * TIMESTEP
        for _ in range(PASSES):
            pushed = fit_curve(_series(readings.of("push", j), j, late, offset, None, "push",
                                       spool_flow[j]), delay[j], lag[j], deadband[j], PUSH_TAUS)
            area[j], spool_flow[j] = curve((coef, reach), (pushed[5], pushed[6]))
    tracks = np.array([band(readings.of("track", k), bias) for k in (0, 1)])
    return Estimate(delay=delay, lag=lag, deadband=deadband, area=area, spool_flow=spool_flow,
                    sensor_latency=late, pressure_offset=offset, band=tracks)
