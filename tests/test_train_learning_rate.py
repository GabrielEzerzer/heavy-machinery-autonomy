import json

import pytest


def saved_rates(checkpoint):
    from stable_baselines3.common.save_util import load_from_zip_file

    data, params, _ = load_from_zip_file(checkpoint / "model.zip", device="cpu")
    groups = params["policy.optimizer"]["param_groups"]
    return data["learning_rate"], {group["lr"] for group in groups}


@pytest.mark.train_extra
def test_a_resumed_run_trains_at_the_rate_it_is_given_or_else_the_rate_it_kept(tmp_path):
    from hma.train.__main__ import main

    run, rollout = tmp_path / "run", ["--procs", "1", "--machines", "1", "--batch", "70"]
    main(["train", "--out", str(run), "--steps", "350", "--lr", "0.0005", *rollout])
    checkpoint = run / "checkpoint"
    assert saved_rates(checkpoint) == (0.0005, {0.0005})
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    assert config["lr"] == 0.0005
    main(["train", "--out", str(run), "--resume", "--steps", "700", "--lr", "0.0002", *rollout])
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    assert (config["timesteps"], config["lr"]) == (700, 0.0002)
    assert saved_rates(checkpoint) == (0.0002, {0.0002})
    main(["train", "--out", str(run), "--resume", "--steps", "1050", *rollout])
    assert saved_rates(checkpoint) == (0.0002, {0.0002})
    del config["lr"]
    (checkpoint / "config.json").write_text(json.dumps(config), encoding="utf-8")
    main(["train", "--out", str(run), "--resume", "--steps", "1400", *rollout])
    assert saved_rates(checkpoint) == (0.001, {0.001})


@pytest.mark.train_extra
@pytest.mark.parametrize("value", ["0", "-0.001", "nan", "inf"])
def test_a_rate_that_is_not_a_positive_number_is_refused(tmp_path, value):
    from hma.train.__main__ import main

    with pytest.raises(SystemExit, match="--lr must be a finite number above 0"):
        main(["train", "--out", str(tmp_path / "run"), "--lr", value, "--smoke"])
