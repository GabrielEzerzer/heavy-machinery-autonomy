"""The play loop runs both machines to the end of one seed's episode, the display scene shows each
where its own scene has it, held-out seeds are refused, and each frame tile's caption says what its
controller is. A frames directory must be new or empty and outside the repository, and --speed is
refused without --frames or when not a finite number above 0."""

import json

import mujoco
import numpy as np
import pytest

from hma.machine import machine_prefix
from hma.machine.model import MACHINE_SPACING
from hma.train.frames import caption
from hma.train.play import episodes, mirror
from hma.train.scene import PropScene
from hma.train.task import DEV_BASE, HELD_OUT_BASE

SHORTEST = DEV_BASE + 4


def test_the_baseline_twice_ends_alike_and_is_drawn_where_it_stands():
    *_, (scenes, outcomes) = episodes("nominal", SHORTEST)
    assert outcomes[0] == outcomes[1]
    assert outcomes[0]["seed"] == SHORTEST and outcomes[0]["decisions"] == 217
    display = PropScene(2, "nominal")
    for slot in range(2):
        display.reset(slot, SHORTEST)
    mirror(display, scenes)()
    for slot, scene in enumerate(scenes):
        mujoco.mj_kinematics(scene.model, scene.data)
        for body in ("base", "upper", "arm", "bucket"):
            shown = display.data.body(machine_prefix(slot) + body).xpos
            stands = scene.data.body(machine_prefix(0) + body).xpos
            np.testing.assert_allclose(shown - stands, [0.0, slot * MACHINE_SPACING, 0.0],
                                       atol=1e-9)


def test_a_held_out_seed_is_refused():
    with pytest.raises(ValueError, match="held-out"):
        next(episodes("nominal", HELD_OUT_BASE))


def test_each_caption_says_what_the_controller_is():
    flags = {"told_base": False, "centred_base": False, "calibrated_base": False}
    assert caption(None) == "baseline: scripted tracker"
    assert caption(None, calibrated=True) == "calibrated base alone, no training"
    assert caption({**flags, "timesteps": 403_200}) == "after 0.4M steps of training"
    assert caption({**flags, "told_base": True, "timesteps": 3_348_000}) == (
        "told base, 3.3M steps of training")
    assert caption({**flags, "calibrated_base": True, "timesteps": 3_348_000}) == (
        "after calibration, with 3.3M steps of training")


def test_several_checkpoints_play_as_frames_and_only_told_ones_on_the_calibrated_base(
        tmp_path, monkeypatch):
    from hma.train import play
    from hma.train.__main__ import main

    paths = []
    for name, config in (("plain", {}), ("told", {"told_base": True})):
        (tmp_path / name).mkdir()
        (tmp_path / name / "config.json").write_text(
            json.dumps({"scale": 0.3, "mode": "residual", **config}), encoding="utf-8")
        paths += ["--checkpoint", str(tmp_path / name)]
    with pytest.raises(SystemExit, match="only with --frames"):
        main(["play", *paths])
    lineups = []
    monkeypatch.setattr(play, "write_lineup", lambda *args: lineups.append(args))
    main(["play", *paths, "--calibrated-base", "--frames", str(tmp_path / "frames"),
          "--speed", "1.25"])
    ((out, _, _, checkpoints, calibrated, kind, speed),) = lineups
    assert out == tmp_path / "frames" and kind == "prop" and speed == 1.25
    assert checkpoints == [str(tmp_path / "plain"), str(tmp_path / "told")]
    assert calibrated == [False, True]
    with pytest.raises(SystemExit, match="trained on the told base"):
        main(["play", *paths[:2], "--calibrated-base", "--frames", str(tmp_path / "frames")])


def test_frames_refuse_a_used_directory_one_inside_the_repository_and_a_bad_speed(tmp_path,
                                                                                  monkeypatch):
    from hma.train import play
    from hma.train.__main__ import REPO, main

    lineups = []
    monkeypatch.setattr(play, "write_lineup", lambda *args: lineups.append(args))
    used = tmp_path / "used"
    used.mkdir()
    (used / "00000.png").write_bytes(b"")
    with pytest.raises(SystemExit, match="already holds files"):
        main(["play", "--frames", str(used)])
    with pytest.raises(SystemExit, match="--frames must lie outside the repository"):
        main(["play", "--frames", str(REPO / "frames")])
    with pytest.raises(SystemExit, match="only with --frames"):
        main(["play", "--speed", "2"])
    for speed in ("0", "-1", "nan", "inf"):
        with pytest.raises(SystemExit, match="finite number above 0"):
            main(["play", "--frames", str(tmp_path / "new"), "--speed", speed])
    assert not lineups and not (REPO / "frames").exists()
    main(["play", "--frames", str(tmp_path / "new")])
    ((_, _, _, _, _, _, speed),) = lineups
    assert speed == 1.0
