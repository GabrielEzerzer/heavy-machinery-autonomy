"""Record one coarse CPU dig, then damage one physical exchange at a time in a still-valid archive.
Each control must trip only the check written for it, so one check cannot hide behind another.
"""

import re
import sys
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import pytest
import warp as wp

import hma.world.verify as checks
from hma.world.articulation import articulated_model, sync
from hma.world.cutting import Cutting
from hma.world.dig import FPS, Dig, schedule
from hma.world.drive import RADIUS
from hma.world.material import SOILS
from hma.world.verify import _compare, _overlap, _pass, main, verify

_STAGES = schedule()[1]
_AT = {name: _STAGES.index(name) for name in dict.fromkeys(_STAGES)}
_SAND = SOILS["sand"]
_STICKY = replace(_SAND, adhesion=500.0)
_KG = _SAND.density * 0.1**2
_SIDE, _FAR_PILE = 0, 199
_NQ = 21
_ROLLERS = [(11 + i, 10 + i, 1 / RADIUS) for i in range(10)]
_ARRAYS = {
    "frames": "_frames",
    "mean_velocity": "_mean_velocity",
    "oil": "_oil",
    "offsets": "_offsets",
    "cells": "_cells",
    "values": "_values",
    "parts": "_parts",
    "cut_cells": "_cut_cells",
    "cut_kg": "_cut_kg",
    "cut_offsets": "_cut_offsets",
    "particles": "_packets",
    "packet_offsets": "_packet_offsets",
    "slots": "_slots",
    "packet_velocity": "_velocity",
}


@pytest.fixture(scope="module")
def recording(tmp_path_factory):
    path = tmp_path_factory.mktemp("dig") / "coarse.npz"
    live = Dig(device="cpu", dx=0.1)
    live.record(path)
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    return SimpleNamespace(path=path, data=data, live=live.earthwork(), result=verify(path))


@pytest.fixture
def exact(monkeypatch):
    """Refuse even a gram the checker cannot explain."""
    monkeypatch.setattr(checks, "_STRAY_KG", 0.0)


@pytest.fixture(scope="module")
def world(recording):
    return Dig(replay=recording.path)


def test_undamaged_two_pass_recording_passes_every_check(recording):
    result = recording.result
    assert not result["failures"]
    assert result["final"] == recording.live
    assert result["final"]["delivered_kg"] > 200
    for event in result["passes"]:
        assert event["carry_kg"] > 50
        assert event["delivery_kg"] == pytest.approx(event["carry_kg"], abs=0.1)


def test_following_the_recorded_bucket_alone_picks_up_the_recorded_load(recording):
    from hma.world.paths import Bed, follow, recorded

    dig = Dig(replay=recording.path)
    pose, _ = recorded(recording.path, dig.hz)
    first = int((dig._frames[:, -12] > 0).argmax())
    start, stop = (frame * dig.hz // FPS for frame in (first - 4, first + 60))
    bed = Bed(dig.model, 0.1, dig.hz, size=20)
    (row,), _ = follow(bed, pose[start : stop + 1], [("cut", stop - start)])
    dig.step(first + 60)
    assert dig.inventory[1] > 50
    assert row["cut_kg"] == pytest.approx(dig.inventory[0], rel=0.01)
    assert row["held_kg"] == pytest.approx(dig.inventory[1], rel=0.01)


def test_reference_comparison_limits_change_and_needs_a_passing_reference(recording):
    reference = recording.result
    assert reference["resistance_includes_weight"] is False
    legacy = dict(reference, resistance_includes_weight=True)
    with pytest.raises(ValueError, match="carried weight"):
        _compare(deepcopy(reference), legacy)
    for scale, failed in ((0.85, True), (0.91, False), (1.09, False), (1.11, True)):
        candidate = deepcopy(reference)
        candidate["passes"][1]["carry_kg"] *= scale
        _compare(candidate, reference)
        assert candidate["relative_change"]["carry_2"] == pytest.approx(scale - 1)
        assert candidate["failures"] == (["Carry or total cut changed by more than 10%"] * failed)
    candidate = deepcopy(reference)
    candidate["final"]["cut_kg"] *= 1.11
    _compare(candidate, reference)
    assert candidate["failures"]
    for key, limit in (("positive_work_j", 0.1), ("peak_resistance_n", 0.2)):
        candidate = deepcopy(reference)
        candidate["monitor"][key] *= 1 + limit + 0.01
        _compare(candidate, reference)
        assert candidate["failures"] == [f"{key} changed by more than {limit:.0%}"]
    for change in (
        {"inspect_wall": True},
        {"failures": ["Backward draw at frame 1"]},
        {"material": "clay"},
    ):
        with pytest.raises(ValueError, match="passing reference"):
            _compare(deepcopy(reference), reference | change)


def test_other_schedules_and_steel_outside_the_bed_are_refused(recording, world, tmp_path):
    commands = schedule(legacy=True)[0]
    count = len(commands) + 1
    data = recording.data
    legacy = {k: data[k] for k in ("device", "material", "versions", "dx", "hz", "model_sha256")}
    legacy |= dict(
        commands=commands,
        frames=np.repeat(data["frames"][:1], count, axis=0),
        oil=np.repeat(data["oil"][1:2], count),
        offsets=np.zeros(count + 1, np.int64),
        cells=np.zeros(0, np.int32),
        values=np.zeros((0, 2), np.float32),
    )
    path = tmp_path / "legacy.npz"
    np.savez(path, **legacy)
    assert Dig(replay=path).commands.shape == commands.shape
    with pytest.raises(ValueError, match="two-pass schedule"):
        verify(path)
    w = _load(world, data)
    w.data.qpos[0] = 12
    sync(w.model, w.data)
    with pytest.raises(ValueError, match="outside the bed"):
        _overlap(w, "bucket_shell")


def test_command_line_exits_on_failed_checks_and_invalid_input(
    recording, tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(checks, "_pass", lambda *_: {"steel": {}})
    monkeypatch.setattr(sys, "argv", ["verify", str(recording.path)])
    main()
    assert '"failures": []' in capsys.readouterr().out
    data = deepcopy(recording.data)
    _rolling(data)
    damaged = tmp_path / "damaged.npz"
    np.savez(damaged, **data)
    invalid = tmp_path / "invalid.npz"
    invalid.write_text("not a recording")
    for path in (damaged, invalid):
        monkeypatch.setattr(sys, "argv", ["verify", str(path)])
        with pytest.raises(SystemExit) as stop:
            main()
        assert stop.value.code == 1


def _found(check, *args):
    failures = []
    check(*args, failures)
    return failures


def _kind(failure):
    return re.sub(r" at frame \d+$", "", failure)


def _bump(n):
    return np.sin(2 * np.pi * np.linspace(0, 1, n))


def _ramp(n):
    return np.sin(np.pi * np.linspace(0, 1, n)) ** 2


def _move(data, dofs, start, rate, metres):
    frames = data["frames"]
    shape = np.r_[0, np.cumsum((rate[1:] + rate[:-1]) / (2 * FPS))]
    gain = metres / shape.max()
    end = start + len(rate)
    for q, v, scale in dofs:
        frames[start:end, q] += gain * scale * shape
        frames[end:, q] += gain * scale * shape[-1]
        frames[start:end, _NQ + v] += gain * scale * rate
        data["mean_velocity"][start:end, v] += gain * scale * np.diff(shape, prepend=0) * FPS


def _travel(data, start, rate, metres):
    _move(data, [(0, 0, 1), *_ROLLERS], start, rate, metres)


def _edit(data, frame, cell, kg, until=None):
    offsets, cells, values = data["offsets"], data["cells"], data["values"]
    owner = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    for at in (frame, until):
        if at is None:
            continue
        a, b = offsets[at : at + 2]
        if cell in cells[a:b]:
            continue
        earlier = (cells == cell) & (owner < at)
        row = values[earlier][-1] if earlier.any() else np.zeros(2, np.float32)
        position = a + np.searchsorted(cells[a:b], cell)
        cells = np.insert(cells, position, cell)
        parts = data["parts"]
        parts = np.insert(parts, position, parts[earlier][-1] if earlier.any() else 0, axis=0)
        values, data["parts"] = np.insert(values, position, row, axis=0), parts
        owner = np.insert(owner, position, at)
        offsets[at + 1 :] += 1
    span = (cells == cell) & (owner >= frame) & (owner < (until or len(offsets)))
    values[span, 0] += np.float32(kg / _KG)
    data["parts"][span] += np.float32(kg / _KG)
    data["cells"], data["values"] = cells, values


def _packet(data, frame, xyz, kg):
    starts = data["packet_offsets"]
    data["particles"] = np.insert(data["particles"], starts[frame], [*xyz, kg], axis=0)
    data["slots"] = np.insert(data["slots"], starts[frame], 0)
    data["packet_velocity"] = np.insert(data["packet_velocity"], starts[frame], np.zeros(3), axis=0)
    starts[frame + 1 :] += 1


def _packets(data, frame):
    a, b = data["packet_offsets"][frame : frame + 2]
    return data["particles"][a:b]


def _load(world, data, soil=_SAND):
    for key, name in _ARRAYS.items():
        setattr(world, name, data[key])
    world.soil = soil
    world._validate()
    world._validate_cuts()
    world.reset()
    return world


def _at(world, data, frame):
    _load(world, data).step(frame)
    return world


def _cell(xy):
    return int(
        np.ravel_multi_index(tuple(np.floor((np.asarray(xy) + 10) / 0.1).astype(int)), (200, 200))
    )


def _losses(world, data, frame):
    w = _at(world, data, frame - 1)
    tip = w.data.site("bucket_tip").xpos
    change = slice(data["offsets"][frame], data["offsets"][frame + 1])
    cells = data["cells"][change]
    loss = w.height.ravel()[cells] + w.compaction.ravel()[cells] - data["values"][change].sum(1)
    xy = (np.column_stack(np.unravel_index(cells, w.height.shape)) + 0.5) * 0.1 - 10
    local = (loss > 0) & (np.linalg.norm(xy - tip[:2], axis=1) < 0.85)
    return cells[local], loss[local] * _KG


def _quiet_flight(data):
    released = data["frames"][:, -9]
    for frame in range(_AT["Dump 1"], _AT["Return 1"]):
        if len(_packets(data, frame)) and released[frame] == released[frame - 1]:
            return frame
    raise AssertionError("No flight without release in the first dump")


def _pose_step(data):
    data["frames"][_AT["Stow"] + 56, 7] += 0.02


def _pose_drift(data):
    data["mean_velocity"][_AT["Stow"] + 16 : _AT["Stow"] + 96, 6] += 1e-4


def _frame_end_drift(data):
    del data["mean_velocity"]
    data["frames"][_AT["Stow"] + 16 : _AT["Stow"] + 96, _NQ + 6] += 0.064


def _settled(data):
    data["frames"][FPS, -8:-6] *= 0.97


def _unsupported(data):
    data["frames"][_AT["Along cut"] + 64, -8] = 0


def _extra_cut(data, frame, cell, kg):
    a, b = data["cut_offsets"][frame : frame + 2]
    at = a + np.searchsorted(data["cut_cells"][a:b], cell)
    if at < b and data["cut_cells"][at] == cell:
        data["cut_kg"][at] += kg
        return
    data["cut_offsets"][frame + 1 :] += 1
    data["cut_cells"] = np.insert(data["cut_cells"], at, cell)
    data["cut_kg"] = np.insert(data["cut_kg"], at, kg)


def _rehandled(data):
    frame = _AT["Return 1"] + 1
    cell = _cell((0, 0))
    data["frames"][frame:, -12:-10] += 0.01
    _extra_cut(data, frame, cell, 0.01)
    _edit(data, frame, cell, -0.01)


def _crept(data):
    _move(data, [(1, 1, 1)], _AT["Stow"], _bump(97), 0.08)


def _slipping(data):
    _move(data, _ROLLERS, _AT["Drive"], _ramp(len(data["frames"]) - _AT["Drive"]), -0.4)


def _drive_drift(data):
    f = data["frames"]
    f[_AT["Stow"] + 56 : _AT["Stow"] + 64, _NQ] += 0.16
    f[_AT["Along cut"] + 48 : _AT["Along cut"] + 64, _NQ] -= 0.16


def _late(data):
    _travel(data, _AT["Brake"] - 96, _bump(193), -0.35)


def _rolling(data):
    data["frames"][-1, _NQ] = 0.05


def _short(data):
    _travel(data, _AT["Brake"], _ramp(len(data["frames"]) - _AT["Brake"]), -0.25)


_WHOLE_RUN = {
    _pose_step: "Pose disagrees with velocity",
    _pose_drift: "Pose disagrees with velocity",
    _frame_end_drift: "Pose disagrees with velocity",
    _settled: "Settled loads differ from machine weight by more than 1%",
    _unsupported: "Missing track support after settling",
    _rehandled: "Unexpected cutting during Return 1",
    _crept: "Parked machine moved more than 50 mm",
    _slipping: "Belt travel disagrees with base motion",
    _drive_drift: "Drive displacement disagrees with recorded velocity",
    _late: "Insufficient progress before braking",
    _rolling: "Incomplete drive or failure to stop",
    _short: "Incomplete drive or failure to stop",
}


@pytest.mark.parametrize(
    ("damage", "reason"), _WHOLE_RUN.items(), ids=[d.__name__ for d in _WHOLE_RUN]
)
def test_each_whole_run_check_rejects_only_its_damage(
    recording, tmp_path, monkeypatch, damage, reason
):
    data = deepcopy(recording.data)
    damage(data)
    path = tmp_path / "damaged.npz"
    np.savez(path, **data)
    monkeypatch.setattr(checks, "_pass", lambda *_: {"steel": {}})
    assert {_kind(f) for f in verify(path)["failures"]} == {reason}


def test_speed_that_reads_high_at_every_frame_end_is_not_a_fault(recording, tmp_path):
    data = deepcopy(recording.data)
    data["frames"][1:, _NQ + 9] += 0.004
    path = tmp_path / "ripple.npz"
    np.savez(path, **data)
    assert verify(path)["failures"] == []


@pytest.fixture(scope="module", params=["cpu", "cuda:0"])
def long_dig(request):
    """Integrate 400 s whose speed peaks at every frame end, at the precision of the device."""
    precision = float if request.param == "cpu" else np.float32
    model = articulated_model(tracks=True)
    t = np.arange(1, 400 * 256 + 1) / 256
    v = np.zeros((len(t), model.nv))
    v[:, 0], v[:, 10:] = 0.01, 0.01 / RADIUS
    for dof, period in ((2, 7), (3, 11), (4, 13), (5, 17), (6, 19), (7, 23), (8, 29), (9, 31)):
        v[:, dof] = (0.02 if dof < 6 else 0.3) * np.sin(2 * np.pi * t / period)
    v *= 1 + 0.08 * np.cos(2 * np.pi * FPS * t)[:, None]
    v = v.astype(precision).astype(float)
    q = np.tile(model.key_qpos[0].astype(precision).astype(float), (len(t) + 1, 1))
    for i, speed in enumerate(v):
        q[i + 1] = q[i]
        mj.mj_integratePos(model, q[i + 1], speed, 1 / 256)
        q[i + 1] = q[i + 1].astype(precision)
    speeds = np.vstack((np.zeros(model.nv), v[7::8]))
    mean = np.vstack((np.zeros(model.nv), v.reshape(-1, 8, model.nv).mean(axis=1)))
    frames = np.hstack((q[::8], speeds))
    return request.param, SimpleNamespace(model=model, hz=256, _frames=frames, _mean_velocity=mean)


def _motion(device, w, **changes):
    return _found(checks._motion, SimpleNamespace(**{**vars(w), **changes}), device)


def test_sound_long_dig_passes_only_with_the_average_velocity(long_dig):
    assert _motion(*long_dig) == []
    (failure,) = _motion(*long_dig, _mean_velocity=None)
    assert _kind(failure) == "Pose disagrees with velocity"


@pytest.mark.parametrize("start", [0, 6400, 12640])
@pytest.mark.parametrize("dof", [0, 4, 8, 12])
def test_slow_false_drift_fails_anywhere_in_a_long_dig(long_dig, start, dof):
    device, w = long_dig
    frames = w._frames.copy()
    turn = np.zeros(w.model.nv)
    for i in range(start, len(frames)):
        turn[dof] = 3e-4 * min(i - start, 160) / FPS
        mj.mj_integratePos(w.model, frames[i, :_NQ], turn, 1)
    assert _motion(device, w, _frames=frames) == [
        f"Pose disagrees with velocity at frame {start + 1}"
    ]


@pytest.fixture(scope="module", params=["cpu", "cuda:0"])
def far_roll(request):
    """Turn the rollers 162 rad at 1024 Hz, then let them creep too slowly to move a single."""
    precision = float if request.param == "cpu" else np.float32
    model = articulated_model(tracks=True)
    speed = np.r_[np.full(270 * FPS, 0.6), np.full(100 * FPS, 1e-3)]
    frames = np.zeros((len(speed) + 1, _NQ + model.nv))
    frames[:, :_NQ] = model.key_qpos[0].astype(precision)
    frames[1:, _NQ + 10 :] = speed[:, None]
    turned = frames[0, 11:_NQ].astype(precision)
    for frame, step in enumerate((speed / 1024).astype(precision), 1):
        for _ in range(1024 // FPS):
            turned += step
        frames[frame, 11:_NQ] = turned
    mean = frames[:, _NQ:].copy()
    return request.param, SimpleNamespace(model=model, hz=1024, _frames=frames, _mean_velocity=mean)


def test_rounding_of_a_far_turned_roller_is_not_a_fault(far_roll):
    device, w = far_roll
    drift = np.abs(w._frames[-1, 11] - w._frames[0, 11] - w._mean_velocity[:, 10].sum() / FPS)
    assert (drift > 0.05) == (device != "cpu")
    assert _motion(device, w) == []


@pytest.mark.parametrize(("dof", "speed"), [(0, 4e-4), (6, 2e-4)])
def test_a_base_or_joint_that_never_moves_as_recorded_still_fails(far_roll, dof, speed):
    device, w = far_roll
    frames, mean = w._frames.copy(), w._mean_velocity.copy()
    frames[:, dof + (dof > 5)] = 9 if dof == 0 else 4.5
    frames[:, _NQ + dof] = mean[1:, dof] = 0
    mean[1:, dof] = speed
    (failure,) = _motion(device, w, _frames=frames, _mean_velocity=mean)
    assert _kind(failure) == "Pose disagrees with velocity"


@pytest.mark.parametrize("start", [0, 4000, 9000])
@pytest.mark.parametrize("shift", [-5e-5, 5e-5])
def test_a_far_turned_roller_shifted_a_little_every_frame_still_fails(far_roll, start, shift):
    device, w = far_roll
    frames = w._frames.copy()
    frames[start:, 13] += shift * np.arange(len(frames) - start)
    (failure,) = _motion(device, w, _frames=frames)
    assert _kind(failure) == "Pose disagrees with velocity"


def _hover(world, data):
    _move(data, [(2, 2, 1)], _AT["Cut 1"], _bump(89), 0.3)


def _cut_away(world, data):
    frame = _AT["Cut 1"] + 32
    cells, loss = _losses(world, data, frame)
    for cell, kg in zip(cells, loss, strict=True):
        _edit(data, frame, cell, 0.2 * kg)
    _edit(data, frame, _SIDE, -0.2 * loss.sum())


def _claimed_spill(world, data):
    """Claim a cut beside the lip that fell straight back, so the bed never changed."""
    frame = _AT["Cut 1"] + 32
    tip = _at(world, data, frame - 1).data.site("bucket_tip").xpos.copy()
    data["frames"][frame:, [-12, -10]] += 200
    _extra_cut(data, frame, _cell(tip[:2] + [0, 0.6]), 200)


def _backward(world, data):
    _move(data, [(9, 8, 1)], _AT["Cut 1"] + 32, _bump(13), -0.06)


def _sideways(world, data):
    f = data["frames"]
    entry = int(np.argmax(f[:, -12] > f[_AT["Enter 1"], -12]))
    _move(data, [(7, 6, 1)], entry - 8, _bump(33), 0.02)


def _sunk(world, data):
    _move(data, [(2, 2, 1)], _AT["Curl 1"], _bump(41), -0.12)


def _heavy(world, data):
    data["frames"][_AT["Swing 1"] + 1 : _AT["Tip 1"] + 1, -1] *= 1.1


def _early_release(world, data):
    frame = _AT["Swing 1"] + 4
    tip = _at(world, data, frame).data.site("bucket_tip").xpos.copy()
    data["frames"][frame:, [-12, -9]] += 0.05
    _extra_cut(data, frame, _SIDE, 0.05)
    _edit(data, frame, _SIDE, -0.05)
    _packet(data, frame, tip, 0.05)
    _edit(data, frame + 1, _cell(tip[:2]), 0.05)


def _detached(world, data):
    frame = _AT["Tip 1"] + 60
    _packets(data, frame)[:, 2] += 2


def _gained(world, data):
    frame = _AT["Swing 1"] + 40
    data["frames"][frame:, -12:-10] += 0.2
    _extra_cut(data, frame, _SIDE, 0.2)
    _edit(data, frame, _SIDE, -0.2)


def _buried(world, data):
    _packets(data, _quiet_flight(data))[:, 2] -= 1


def _buried_cut(world, data):
    _packet(data, _AT["Cut 1"] + 1, (0.02, 0.02, -0.3), 0.01)


def _scraped(world, data):
    frame = _quiet_flight(data)
    w = _at(world, data, frame)
    packet = _packets(data, frame)[0]
    i, j = ((packet[:2] + 10) / 0.025).astype(int)
    packet[2] = w.ground[i, j] - 0.04


def _hidden_landing(world, data):
    frame = _quiet_flight(data)
    _edit(data, frame, _SIDE, 1, until=frame + 1)
    _edit(data, frame, _FAR_PILE, -1, until=frame + 1)


def _retained(world, data):
    frame = _AT["Curl 1"] + 16
    cells, loss = _losses(world, data, frame)
    for cell, kg in zip(cells, loss.astype(float) / loss.sum(dtype=float), strict=True):
        _edit(data, frame, cell, -kg)
        _extra_cut(data, frame, cell, kg)
    data["frames"][frame:, -12:-10] += 1


def _misplaced(world, data):
    frame = _AT["Return 1"]
    i, j = np.unravel_index(np.argmax(_at(world, data, frame).height[:, 120:]), (200, 80))
    _edit(data, frame, int(i * 200 + j + 120), -1)
    _edit(data, frame, _SIDE, 1)


def _still_flying(world, data):
    frame = _AT["Return 1"]
    _edit(data, frame, _SIDE, -0.2, until=frame + 1)
    _packet(data, frame, (-9.95, -9.95, 1), 0.2)


_PASS = [
    (_hover, _SAND, {"Cut above soil"}),
    (_cut_away, _SAND, {"Cut away from bucket"}),
    (_claimed_spill, _SAND, {"Cut away from bucket"}),
    (_backward, _SAND, {"Backward draw"}),
    (_sideways, _SAND, {"Pass 1 missing or misaligned entry"}),
    (_sunk, _SAND, {"Pass 1 underside exceeds 50 mm"}),
    (_heavy, _SAND, {"Pass 1 swing force disagrees with carried weight"}),
    (_early_release, _SAND, {"Missing swing to receiving area"}),
    (_detached, _SAND, {"Release away from bucket"}),
    (_gained, _SAND, {"Load changed in swing"}),
    (_buried_cut, _SAND, {"Airborne material underground"}),
    (_buried, _SAND, {"Airborne material underground"}),
    (_scraped, _SAND, {"Airborne material underground"}),
    (_hidden_landing, _SAND, {"Delivery and flight disagree"}),
    (_retained, _SAND, {"Pass 1 did not empty into the receiving area"}),
    (_retained, _STICKY, set()),
    (_misplaced, _STICKY, {"Pass 1 release did not reach the receiving area"}),
    (_still_flying, _SAND, {"Pass 1 missing pickup, flight or landing"}),
]


@pytest.mark.parametrize(
    ("damage", "soil", "expected"),
    _PASS,
    ids=[d.__name__ + ("_sticky" if soil is _STICKY else "") for d, soil, _ in _PASS],
)
def test_each_pass_check_rejects_only_its_damage(world, recording, damage, soil, expected):
    data = deepcopy(recording.data)
    damage(world, data)
    failures = _found(_pass, _load(world, data, soil), 1)
    assert {_kind(f) for f in failures} == expected


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("hit", [False, True])
def test_packet_must_land_where_it_crosses_the_raised_soil(reverse, hit):
    w = SimpleNamespace(_dx=0.1, height=np.zeros((200, 200)))
    ground = np.zeros((800, 800))
    start = np.array([[0.01, 0.01, 0.14]])
    end = np.array([[0.09, 0.08, 0.14]])
    if reverse:
        start, end = end, start
    cells = np.array([100 * 200 + 100])
    parts = np.zeros((1, 16))
    parts[0, 5 if hit else 3] = 0.15
    exchange = (cells, np.array([0.15]), None)
    failures = []
    impacts = start, end, np.array([0.15])
    checks._landing(w, 1, ground, cells, parts, impacts, exchange, failures)
    assert not ground.any()
    assert failures == ([] if hit else ["Packet disappeared above ground at frame 1"])


def test_packet_above_bed_cannot_vanish(recording):

    world = Dig(replay=recording.path)
    start, end = world._packet_offsets[_AT["Tip 1"] : _AT["Return 1"] + 1][[0, -1]]
    slot = world._slots[start]
    affected = world._slots[start:end] == slot
    world._packets[start:end, 2][affected] += 0.4
    last = start + np.flatnonzero(affected)[-1]
    arrival = np.searchsorted(world._packet_offsets, last, side="right")
    failures = _found(checks._terrain_events, world)
    assert failures == [f"Packet disappeared above ground at frame {arrival}"]


def test_tall_cell_beside_a_packet_does_not_hide_that_it_vanished(recording, world):
    data = deepcopy(recording.data)
    starts, slots = data["packet_offsets"], data["slots"]
    first, stop = starts[[_AT["Tip 1"], _AT["Return 1"]]]
    path = first + np.flatnonzero(slots[first:stop] == slots[first])
    arrival = int(np.searchsorted(starts, path[-1], side="right"))
    w = _at(world, data, arrival - 1)
    ground = w.ground.copy()
    w.step()
    x, y, z = data["particles"][path[-1], :3] + data["packet_velocity"][path[-1]] / FPS
    i, j = int((x + 10) / 0.025), int((y + 10) / 0.025)
    near = slice(i - 1, i + 2), slice(j - 1, j + 2)
    top = max(ground[near].max(), w.ground[near].max())
    data["particles"][path, 2] += top + 0.14 + 4.905 / FPS**2 - z
    a, b = data["offsets"][arrival : arrival + 2]
    row = a + np.searchsorted(data["cells"][a:b], i // 4 * 200 + j // 4)
    assert row < b and data["cells"][row] == i // 4 * 200 + j // 4
    parts = data["parts"][row]
    tall = (i + 2) % 4 * 4 + (j + 2) % 4
    rise = top + 0.2 - parts[tall]
    parts -= rise / 15
    parts[tall] += rise * 16 / 15
    failures = _found(checks._terrain_events, _load(world, data))
    assert failures == [f"Packet disappeared above ground at frame {arrival}"]


@pytest.mark.parametrize("place, metres", [("track", 0.16), ("lip", 0.16), ("landing", 0.4)])
def test_contact_cells_cannot_trade_height_out_of_reach(recording, world, place, metres):
    data = deepcopy(recording.data)
    frame = _AT["Cut 1"] + 20
    if place == "landing":
        w = _load(world, data)
        after = range(_AT["Dump 1"], _AT["Return 1"])
        frame = next(i for i in after if len(checks._impacts(w, i)[1]))
    w = _at(world, data, frame - 1)
    a, b = data["offsets"][frame : frame + 2]
    target = np.array([-0.45, -1.25])
    if place == "lip":
        target = w.data.site("bucket_tip").xpos[:2]
    elif place == "landing":
        target = checks._impacts(w, frame)[1][0, :2]
    gap = np.linalg.norm(checks._centres(w, data["cells"][a:b]) - target, axis=1)
    assert gap.min() < 0.2
    data["parts"][a + gap.argmin(), :2] += np.float32([metres, -metres])
    failures = _found(checks._terrain_events, _load(world, data))
    assert failures == [f"Unexplained change within a column at frame {frame}"]


def test_remote_mass_transfer_cannot_cancel_by_next_tick(recording, world):

    data = deepcopy(recording.data)
    _edit(data, 40, _SIDE, 1, until=41)
    _edit(data, 40, 39999, -1, until=41)
    w = _load(world, data)
    failures = _found(checks._terrain_events, w)
    assert failures == ["Unexplained terrain change at frame 40"]


def test_missing_deposit_is_detected_before_next_update_restores_column(recording, world):
    data = deepcopy(recording.data)
    frame = _AT["Dump 1"] - 1
    w = _at(world, data, frame - 1)
    a, b, c = data["offsets"][frame : frame + 3]
    cells = data["cells"][a:b]
    before = w.height.ravel()[cells].astype(float) + w.compaction.ravel()[cells]
    gain = (data["values"][a:b].sum(axis=1, dtype=float) - before) * _KG
    restored = np.isin(cells, data["cells"][b:c])
    drop = a + np.flatnonzero(restored & (gain > 0.1) & (gain < 0.001 * w.inventory[0]))[0]
    data["cells"] = np.delete(data["cells"], drop)
    data["values"] = np.delete(data["values"], drop, axis=0)
    data["parts"] = np.delete(data["parts"], drop, axis=0)
    data["offsets"][frame + 1 :] -= 1
    failures = _found(checks._terrain_events, _load(world, data))
    assert failures == [f"Unbalanced local soil transfer at frame {i}" for i in (frame, frame + 1)]


def test_pile_must_form_near_landing(recording, world):
    data = deepcopy(recording.data)
    cells = data["cells"]
    cells[cells % 200 >= 120] += 40 * 200
    for a, b in zip(data["offsets"][:-1], data["offsets"][1:], strict=True):
        order = np.argsort(cells[a:b])
        cells[a:b] = cells[a:b][order]
        for key in ("values", "parts"):
            data[key][a:b] = data[key][a:b][order]
    failures = _found(checks._terrain_events, _load(world, data))
    assert [_kind(f) for f in failures] == ["Landing away from deposit"]


@pytest.mark.parametrize(
    "key",
    [
        "shaft_j",
        "positive_work_j",
        "peak_resistance_n",
        "peak_tilt_rad",
        "max_pressure_pa",
        "max_power_w",
    ],
)
def test_summary_cannot_undercut_recorded_samples(world, recording, monkeypatch, key):
    w = _load(world, recording.data)
    monkeypatch.setitem(w.summary, key, 0)
    if key == "shaft_j":
        monkeypatch.setitem(w.summary, "residual_j", 0.0)
    errors = _found(checks._measurements, w)
    assert errors == [f"Recorded {key} below observed samples"]


def test_independent_slopes_cannot_trade_material():
    x = np.array([8, 10, 90, 91, 92])
    y = np.array([7, 9, 3, 5, 6])
    free = np.zeros(5, bool)
    change = np.array([0.02, -0.02, -0.05, 0.03, 0.02])
    assert checks._balanced_slopes(x, y, 2, free, change)
    change[0] += 0.001
    change[-1] -= 0.001
    assert not checks._balanced_slopes(x, y, 2, free, change)
    free[0] = True
    assert not checks._balanced_slopes(x, y, 2, free, change)
    free[2] = True
    assert checks._balanced_slopes(x, y, 2, free, change)


@pytest.mark.parametrize(
    "pickup, cut_offset, deposit_offset, valid",
    [
        (0.0, 0, 0, True),
        (0.5, 0, 0, True),
        (1.0, 0, 0, True),
        (1.5, 0, 0, True),
        (1.5, 0, 40, False),
        (1.5, 40, 0, True),
        (1.5, 40, 80, False),
    ],
)
def test_overlapping_landing_and_cut(pickup, cut_offset, deposit_offset, valid):
    centre = 200 * 400 + 200
    dx = 0.05
    changes = {centre + cut_offset: -pickup}
    target = centre + deposit_offset
    changes[target] = changes.get(target, 0) + 1
    cells = np.array(sorted(i for i, kg in changes.items() if kg), dtype=int)
    values = np.zeros((len(cells), 2))
    values[:, 0] = [changes[i] / (dx**2 * _SAND.density) for i in cells]
    w = SimpleNamespace(
        index=0,
        soil=_SAND,
        _dx=dx,
        height=np.zeros((400, 400)),
        compaction=np.zeros((400, 400)),
        _offsets=np.array([0, 0, len(cells)]),
        _cells=cells,
        _values=values,
        _frames=np.zeros((2, 12)),
        _packet_offsets=np.array([0, 1, 1]),
        _slots=np.array([1]),
        _packets=np.array([[0.025, 0.025, 0.002, 1.0]]),
        _velocity=np.zeros((1, 3)),
        _cut_offsets=np.array([0, 0, int(pickup > 0)]),
        _cut_cells=np.array([centre + cut_offset] if pickup else [], dtype=np.int32),
        _cut_kg=np.array([pickup] if pickup else []),
    )
    errors = []
    exchange = checks._exchange(w, 1, cells, values[:, 0] * dx**2 * _SAND.density)
    ground, heights = w.height.copy(), values[:, 0]
    checks._landing(w, 1, ground, cells, heights, checks._impacts(w, 1), exchange, errors)
    assert errors == ([] if valid else ["Landing away from deposit at frame 1"])
    if valid and pickup:
        tip = np.array([0.025, 0.025 + dx * cut_offset, 0])
        assert checks._cut_source(w, tip) == pytest.approx((0, pickup, 0))
        w._cut_cells += 80
        assert checks._cut_source(w, tip)[1] == 0


def _shaved_wall(dx=0.025, passes=((0.0078, -0.15), (0.0, -0.02)), pace=1 / 256, chatter=0.0):
    """Cut a trench whose edge splits a row of cells, then shave the part still standing.

    The lip can chatter forward and back on alternate steps.
    """
    n, hz = 48, 256
    tool = Cutting(1, dx, 1 / hz, "cpu")
    tool.record_cuts(True)
    height = wp.zeros((1, n, n), dtype=float, device="cpu")
    compaction = wp.zeros_like(height)
    pose = wp.zeros((1, 2), dtype=wp.transform, device="cpu")
    velocity = wp.zeros((1, 2), dtype=wp.spatial_vector, device="cpu")
    wrench = wp.zeros_like(velocity)
    pitch = np.radians(215)
    pose.numpy()[0, 1, 3:] = [0, np.sin(pitch / 2), 0, np.cos(pitch / 2)]
    ends, after, steps = [], [], []

    def place(x, y, z, speed=0):
        pose.numpy()[0, 1, :3] = [x - 1.23 * np.sin(pitch), y, z - 1.23 * np.cos(pitch)]
        velocity.numpy()[0, 1, 3] = speed
        tool.apply(height, compaction, pose, velocity, wrench)

    def keep(x, y, z, later=0.0):
        ends.append((np.array([x, y, z]), np.array([0.0, 1.0, 0.0])))
        after.append((np.array([x + later, y, z]), ends[-1][1]))
        cut = tool.take_cuts()[0].reshape(-1, round(20 / dx))[:n, :n].ravel()
        steps.append((height.numpy()[0].ravel().copy(), cut))

    for y, z in passes:
        for level in (0.3, z):
            place(0.25, y, level)
            keep(0.25, y, level)
        for frame in range(12):
            for step in range(1, 9):
                x = 0.25 - (8 * frame + step) * pace - chatter * (-1) ** step
                place(x, y, z, -1)
            keep(x, y, z, 2 * chatter - pace)
        place(x, y, 0.3)
        keep(x, y, 0.3)
    cuts = [np.flatnonzero(cut) for _, cut in steps]
    w = SimpleNamespace(
        job=None,
        soil=_SAND,
        hz=hz,
        after=after,
        _lip_samples=tool._bed.samples,
        _dx=dx,
        height=np.zeros((n, n)),
        _offsets=np.arange(len(steps) + 1) * n * n,
        _cells=np.tile(np.arange(n * n), len(steps)),
        _values=np.concatenate([np.column_stack((h, 0 * h)) for h, _ in steps]),
        _cut_offsets=np.r_[0, np.cumsum([len(c) for c in cuts])],
        _cut_cells=np.concatenate(cuts),
        _cut_kg=np.concatenate([cut[c] for (_, cut), c in zip(steps, cuts, strict=True)]),
    )
    shaved = [i for i in range(len(steps) // 2, len(steps)) if len(cuts[i])]
    means = [steps[i - 1][0][cuts[i]].max() for i in shaved]
    return w, ends, shaved, means


def _samples(cell, n, dx):
    k = np.arange(16)
    offset = np.column_stack((k, k % 4 * 4 + 3 - k // 4)) - 7.5
    centre = (np.array(divmod(cell, n)) + 0.5 - n / 2) * dx
    if dx == 0.025:
        return centre + offset * dx / 16
    return np.vstack(
        [centre + np.array([i, j]) * dx / 4 + offset * dx / 32 for i in (-1, 1) for j in (-1, 1)]
    )


@pytest.mark.usefixtures("exact")
def test_cut_above_cell_mean_needs_standing_soil_under_the_lip():
    w, ends, shaved, means = _shaved_wall()
    assert len(shaved) > 5 and max(means) < -0.02 - 0.05
    assert all(checks._standing_cuts(w, ends))

    def supplied(offset):
        lips = [(e + offset, s) if i in shaved else (e, s) for i, (e, s) in enumerate(ends)]
        result = list(checks._standing_cuts(w, lips))
        return [result[i] for i in shaved]

    assert not any(supplied([0, 0, 0.05]))
    assert not any(supplied([0, 0.0078, 0]))
    first, last = w._cut_offsets[[shaved[0], shaved[-1] + 1]]
    edge, kg = w._cut_cells[first:last].copy(), w._cut_kg.copy()
    claims = []
    for i in shaved[1:]:
        start, end = w._cut_offsets[i : i + 2]
        w._cut_cells[start] = w._cut_cells[start - 1]
        w._cut_kg[start:end] = 0
        w._cut_kg[start] = 0.001 * _SAND.density * w._dx**2
        lips = [*ends[:i], (ends[i][0] + [0, 0, 0.2], ends[i][1])]
        claims.append(list(checks._standing_cuts(w, lips))[-1])
        w._cut_cells[first:last], w._cut_kg[:] = edge, kg
    assert not any(claims)
    w._cut_kg[first:last] *= 2
    assert not any(supplied([0, 0, 0]))
    w._cut_cells[first:last] = edge + 8
    w._cut_kg[:] = kg
    w._cut_kg[:first][np.isin(w._cut_cells[:first], edge + 8)] *= 0.5
    w._cut_kg[first:last] = 0.003 * _SAND.density * w._dx**2 / 16
    assert not any(supplied([0, 0, -0.07]))
    w._cut_offsets = None
    assert not checks._supplied(enumerate(checks._standing_cuts(w, ends)), shaved[0])


@pytest.mark.parametrize("dx", [0.1, 0.05, 0.025])
@pytest.mark.parametrize("short", [1e-3, 2e-5])
@pytest.mark.usefixtures("exact")
def test_standing_soil_just_past_the_lip_supplies_nothing(dx, short):
    edge, pitch, half = -4 * dx * round(0.1 / dx), dx / (32 if dx > 0.025 else 16), 0.425
    passes = ((edge + pitch + half, -0.15), (edge + pitch / 2 + short + half, -0.05))
    w, ends, shaved, _ = _shaved_wall(dx, passes)
    assert not shaved
    n, crossed = len(w.height), 0
    for frame in range(len(ends) // 2 + 2, len(ends) - 1):
        for x in range(n):
            cell = x * n + round(edge / dx) + n // 2
            _, when = checks._crossings(ends[frame - 1 : frame + 1], _samples(cell, n, dx))
            if not np.isfinite(when).any():
                continue
            crossed += 1
            assert np.isfinite(when).sum() < w._lip_samples
            at = w._cut_offsets[frame]
            claim = SimpleNamespace(**vars(w))
            claim._cut_offsets = w._cut_offsets + (np.arange(len(w._cut_offsets)) > frame)
            claim._cut_cells = np.insert(w._cut_cells, at, cell)
            claim._cut_kg = np.insert(w._cut_kg, at, 0.003 * _SAND.density * dx**2)
            assert not list(checks._standing_cuts(claim, ends))[frame]
    assert crossed


def _continued(w, ends, frame, later):
    """Keep the first frames, then add (lip, heights by cell, pickup by cell) for each later one."""
    a, b = w._offsets[frame], w._cut_offsets[frame]
    ground = [h for _, h, _ in later]
    picked = [kg for *_, kg in later]
    flat = [z for h in ground for z in h.values()]
    g = SimpleNamespace(**vars(w))
    g._offsets = np.r_[w._offsets[: frame + 1], a + np.cumsum([len(h) for h in ground])]
    g._cells = np.r_[w._cells[:a], np.array([c for h in ground for c in h], int)]
    g._values = np.vstack([w._values[:a], np.column_stack((flat, np.zeros(len(flat))))])
    g._cut_offsets = np.r_[w._cut_offsets[: frame + 1], b + np.cumsum([len(k) for k in picked])]
    g._cut_cells = np.r_[w._cut_cells[:b], np.array([c for k in picked for c in k], int)]
    g._cut_kg = np.r_[w._cut_kg[:b], [kg for k in picked for kg in k.values()]]
    return list(checks._standing_cuts(g, [*ends[:frame], *(lip for lip, *_ in later)]))[-1]


@pytest.mark.parametrize("dx", [0.1, 0.05, 0.025])
@pytest.mark.usefixtures("exact")
def test_soil_that_arrives_after_the_lip_adds_no_credit(dx):
    w, ends, shaved, _ = _shaved_wall(dx)
    for frame in shaved[:-1]:
        cell = w._cut_cells[w._cut_offsets[frame]]
        ground = w._values[w._offsets[frame] + cell, 0] + 0.02
        tip, across = ends[frame]
        lips = [(tip + [-0.1 * dx * k, 0, 0.4 * dx * k], across) for k in (1, 2)]
        claim = {cell: 0.001 * _SAND.density * dx**2}
        later = [(lips[0], {cell: ground}, {}), (lips[1], {cell: ground - 0.001}, claim)]
        assert not _continued(w, ends, frame + 1, later)


@pytest.mark.parametrize("dx", [0.1, 0.05, 0.025])
@pytest.mark.parametrize("step", [(0, 0, 0), (0, 0, 0.5), (0, 0, 4), (0.01, 0, 0.5)])
@pytest.mark.usefixtures("exact")
def test_lip_that_stops_moving_forward_drops_its_claim(dx, step):
    w, ends, shaved, _ = _shaved_wall(dx, pace=1 / 512 if dx == 0.05 else 1 / 256)
    assert len(shaved) > 2
    for frame in shaved[:-1]:
        picked = slice(*w._cut_offsets[frame : frame + 2])
        claim = dict(zip(w._cut_cells[picked], w._cut_kg[picked], strict=True))
        tip, across = ends[frame]
        on = (tip + [-0.01 * dx, 0, 0], across)
        within_a_cell = np.linalg.norm(tip - ends[frame - 1][0]) < (dx / 2 if dx > 0.025 else dx)
        moving = _continued(w, ends, frame, [(ends[frame], {}, {}), (on, {}, claim)])
        assert moving == within_a_cell
        off = (tip + dx * np.array(step), across)
        for wait in (0, 1, 100):
            later = [(ends[frame], {}, {}), *[(off, {}, {})] * wait, (off, {}, claim)]
            assert not _continued(w, ends, frame, later)


@pytest.mark.parametrize("chatter", [-1e-4, 1e-4])
@pytest.mark.usefixtures("exact")
def test_slow_lip_that_chatters_can_cut_a_sample_neither_frame_reached(monkeypatch, chatter):
    w, seen, *_ = _shaved_wall(passes=[(0.0, -0.15)], pace=6e-5, chatter=chatter)
    monkeypatch.setattr(checks, "_lips", lambda w, before=0: seen if before else w.after)
    assert w._cut_offsets[-1] > 0
    assert all(checks._standing_cuts(w))


@pytest.mark.usefixtures("exact")
def test_recorded_velocity_cannot_put_a_hovering_lip_in_the_soil(monkeypatch):
    w, cutting, shaved, _ = _shaved_wall()
    hovering = [(e + [0, 0, 0.05 * (i in shaved)], a) for i, (e, a) in enumerate(cutting)]
    monkeypatch.setattr(checks, "_lips", lambda w, before=0: cutting if before else hovering)
    result = list(checks._standing_cuts(w))
    assert not any(result[i] for i in shaved)


@pytest.mark.usefixtures("exact")
def test_small_pickup_after_a_chatter_leaves_nothing_standing(monkeypatch):
    n, dx, across = 48, 0.025, np.array([0.0, 1.0, 0.0])
    path = [(0.026, 0.3), (0.026, -0.15), (0.0244, -0.15), (0.0244, 0.3), (0.026, -0.12)]
    ends = [(np.array([x, 0.0, z]), across) for x, z in [*path, (0.023, -0.12)]]
    seen = [*ends[:2], (np.array([0.024, 0.0, -0.15]), across), *ends[3:]]
    first, second = 0.004, 0.003
    height = -(first + np.array([0, second])) / _SAND.density / dx**2
    w = SimpleNamespace(
        job=None,
        soil=_SAND,
        hz=256,
        _dx=dx,
        height=np.zeros((n, n)),
        _offsets=np.array([0, 0, 0, 1, 1, 1, 2]),
        _cells=np.full(2, 24 * n + 24),
        _values=np.column_stack((height, np.zeros(2))),
        _cut_offsets=np.array([0, 0, 0, 1, 1, 1, 2]),
        _cut_cells=np.full(2, 24 * n + 24),
        _cut_kg=np.array([first, second]),
    )
    monkeypatch.setattr(checks, "_lips", lambda w, before=0: seen if before else ends)
    assert list(checks._standing_cuts(w)) == [True] * 5 + [False]


def test_lip_can_be_found_a_physics_step_before_the_frame_ended():
    w = Dig(device="cpu", dx=0.1)
    d, tips = w.data, []
    d.qvel[:] = np.linspace(-0.3, 0.4, w.model.nv)
    for _ in range(2):
        mj.mj_fwdKinematics(w.model, d)
        tips.append(d.site("bucket_tip").xpos.copy())
        frame = np.r_[d.qpos, d.qvel]
        mj.mj_integratePos(w.model, d.qpos, d.qvel, 1 / 256)
    run = SimpleNamespace(model=w.model, _frames=[frame])
    found = [next(checks._lips(run, before))[0] for before in (1 / 256, 0)]
    np.testing.assert_allclose(found, tips, atol=1e-9)


@pytest.mark.parametrize(("grams", "forgiven"), [(0, 100), (0.1, 100), (48, 20), (52, 0)])
def test_cuts_above_the_soil_are_forgiven_only_a_little_a_frame_and_in_total(grams, forgiven):
    n, dx, frames = 40, 0.1, 100
    across = np.array([0.0, 1.0, 0.0])
    lips = [(np.array([0.5 * np.sin(i / 5), 0.0, 0.3]), across) for i in range(frames)]
    cells = np.arange(14, 26) * n + 20
    w = SimpleNamespace(
        job=None,
        soil=_SAND,
        _dx=dx,
        height=np.zeros((n, n)),
        _offsets=np.zeros(frames + 1, int),
        _cells=np.zeros(0, int),
        _values=np.zeros((0, 2)),
        _cut_offsets=np.arange(frames + 1) * len(cells),
        _cut_cells=np.tile(cells, frames),
        _cut_kg=np.full(frames * len(cells), grams / 1000 / len(cells)),
    )
    assert list(checks._standing_cuts(w, lips)) == [True] * forgiven + [False] * (frames - forgiven)


@pytest.mark.parametrize(
    ("ahead", "aside", "account", "credited"),
    [
        (0, 0.5, -10, True),
        (0, -0.5, -10, True),
        (0, 0.5, -9, False),
        (0, 0, -10, False),
        (0.5, 0.5, -10, False),
        (-0.5, -0.5, -10, False),
    ],
)
def test_spill_that_lands_at_once_hides_a_cut_only_where_it_fell(
    recording, world, ahead, aside, account, credited
):
    data = deepcopy(recording.data)
    frame, kg = _AT["Cut 1"] + 32, 0.5
    w = _at(world, data, frame - 1)
    tip = w.data.site("bucket_tip").xpos.copy()
    before = checks._cut_source(w, tip)[1]
    data["frames"][frame:, [-12, account]] += kg
    _extra_cut(data, frame, _cell(tip[:2] + [ahead, aside]), kg)
    w = _at(world, data, frame - 1)
    _, seen, hidden = checks._cut_source(w, tip)
    assert seen < before + 0.9 * kg
    assert seen + hidden == pytest.approx(before + kg if credited else seen, abs=1e-6)


@pytest.mark.parametrize(("soil", "kg"), [(0.0, 0.016), (0.0, 1e-6), (2**-20, 1.0)])
@pytest.mark.usefixtures("exact")
def test_bed_floor_supplies_no_more_than_the_soil_on_it(soil, kg):
    n, cell = 40, 820
    w = SimpleNamespace(
        job=None,
        soil=_SAND,
        _dx=0.1,
        height=np.zeros((n, n)),
        _offsets=np.arange(4),
        _cells=np.full(3, cell),
        _values=np.array([[soil - 2, 0.01], [soil - 2, 0.01], [-2, 0.009]]),
        _cut_offsets=np.array([0, 0, 0, 1]),
        _cut_cells=np.array([cell]),
        _cut_kg=np.array([kg]),
    )
    for z in (0.0, -2.0):
        ends = [(np.array([x, 0.0, z]), np.array([0.0, 1.0, 0.0])) for x in (0.15, 0.1, 0.0)]
        assert list(checks._standing_cuts(w, ends)) == [True, True, False]
