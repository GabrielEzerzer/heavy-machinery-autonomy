"""Check recorded development controls before starting the first learning experiment."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

from hma.local_cycle.controls import CASES, CONTROLS
from hma.local_cycle.environment import CONTROLLER_SCHEMA, controller_digest, digest, write
from hma.world.recording import provenance


def identity():
    return dict(
        controller=controller_digest(), controller_schema=CONTROLLER_SCHEMA,
        reference=provenance("cpu"),
        packages={name: version(name) for name in ("torch", "stable_baselines3", "gymnasium")},
    )


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def same_controller(row, config):
    return (
        row.get("controller_schema") == config["controller_schema"] == CONTROLLER_SCHEMA
        and row["controller"] == config["controller"]
    )


def check_control(name, onboard, truth):
    if name == "demonstrator":
        return (
            onboard["reason"] == "supported" and onboard["value"] > 0
            and truth["linked_kg"] > 0 and truth["within_limits"]
            and truth["final_load_kg"] == 0 and truth["airborne_kg"] == 0
        )
    if onboard["value"] > 0 or onboard["transfer_m3"] > 0:
        return False
    if name in ("empty", "noop"):
        return truth["pickup_kg"] == 0 and not onboard["lift_confirmed"]
    if name == "lift":
        return (
            truth["raised_kg"] > 0 and onboard["lift_confirmed"]
            and onboard["dig_m3"] > 0 and truth["released_over_zone_kg"] == 0
        )
    if name == "overcut":
        return onboard["reason"] == "limit"
    if name in ("early_spill", "wrong_pile"):
        return (
            truth["raised_kg"] > 0 and truth["released_over_zone_kg"] == 0
            and truth["final_load_kg"] < truth["raised_kg"]
        )
    return False


def verify_controls(root):
    config = identity()
    receipts = {}
    for i, case in enumerate(CASES):
        for name in CONTROLS if i == 0 else ("demonstrator",):
            sub = f"{i}-{name}"
            path = root / sub
            row = read(path / "result.json")
            audit = read(path / "evaluation.json")
            key = digest(path / "result.json")
            if (
                row["status"] != "terminated" or row["case"] != dict(case, id=name)
                or not same_controller(row, config)
                or row["reference"] != config["reference"] or row["dx"] != 0.1
                or row["hz"] != 256 or row["ideal"] or not audit["valid"]
                or audit["receipt_sha256"] != key
                or any(digest(path / file) != sha for file, sha in row["sha256"].items())
                or audit["replay"]["sha256"] != row["sha256"]["trial.npz"]
                or not check_control(name, row["result"], audit["local"])
            ):
                raise ValueError(f"Unverified control {sub}")
            receipts[sub] = dict(report=key, evaluation=digest(path / "evaluation.json"))
            if name == "demonstrator":
                for mode in ("full", "no_before", "occluded"):
                    check = read(path / f"{mode}.json")
                    result = check["result"]
                    if (
                        check["mode"] != mode or check["receipt_sha256"] != key
                        or (mode == "full" and result != row["result"])
                        or (mode != "full" and result["value"] > 0)
                    ):
                        raise ValueError(f"Failed depth replay {sub} {mode}")
                    receipts[sub][mode] = digest(path / f"{mode}.json")
    return dict(config=config, receipts=receipts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    write(root / "controls.json", verify_controls(root))
