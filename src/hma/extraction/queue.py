"""Run candidates serially against one fixed development reference.

Repeat the same invocation to recover a missing comparison. Stopped training
attempts stay stopped. Use train --resume separately with an explicit budget.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from hma.extraction.compare import compare
from hma.extraction.train import digest, settings, train


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def rank(result, cases, stage="reach"):
    for role in ("incumbent", "candidate"):
        rows = result[role]["trials"]
        if [row["case"] for row in rows] != cases:
            return None, "incomplete"
        if stage == "extract" and "cut" not in result[role]:
            return None, "incomplete"
    if result.get("decision") != "advance":
        return None, result.get("decision", "incomplete")
    if stage == "extract":
        return result["candidate"]["cut"]["audit"]["residual_m3"], "advance"
    errors = [row["final_rad"] for row in result["candidate"]["trials"]]
    return float(np.mean(errors)), "advance"


def queue(path, reference, cases, candidates, stage="reach", comparison=None):
    if (
        not cases
        or len(set(cases)) != len(cases)
        or not candidates
        or any(type(c) is not int or c < 0 for c in cases)
        or any(
            len(row) != 3
            or any(type(n) is not int for n in row)
            or not 0 <= row[0] < 2**31
            or row[1] < 1
            or row[2] < 1
            for row in candidates
        )
    ):
        raise ValueError("Invalid cases or candidates")
    if sum(row[2] for row in candidates) > (1800 if stage == "extract" else 600):
        raise ValueError("Queue exceeds stage wall budget")
    if stage != "reach" and len({c % 2 for c in cases}) != 2:
        raise ValueError("Include reach and lift cases")
    plan = dict(
        reference=digest(reference),
        transfer_decision=digest(comparison) if comparison else None,
        cases=cases,
        candidates=candidates,
        stage=stage,
        settings=settings(0, stage),
    )
    path.mkdir(parents=True, exist_ok=True)
    manifest = path / "plan.json"
    if manifest.exists() and read(manifest) != plan:
        raise ValueError("Queue configuration changed")
    write(manifest, plan)
    report = dict(best=plan["reference"], decision="retain", attempts=[])
    best = np.inf
    for i, (seed, updates, seconds) in enumerate(candidates):
        root = path / f"candidate-{i}"
        run = root / "run.json"
        if not root.exists():
            try:
                kwargs = dict(transfer=reference, comparison=comparison) if comparison else {}
                train(root, updates, seconds, seed=seed, stage=stage, **kwargs)
            except Exception as exc:
                if not run.exists():
                    root.mkdir(exist_ok=True)
                    write(run, dict(status="failed", reason=str(exc)))
        receipt = read(run) if run.exists() else {}
        item = dict(index=i, status=receipt.get("status", "incomplete"))
        report["attempts"].append(item)
        if item["status"] != "complete":
            item["reason"] = receipt.get("reason", "interrupted")
            continue
        checkpoint = receipt["checkpoints"][-1]
        policy = root / checkpoint["file"]
        if digest(policy) != checkpoint["sha256"] or digest(reference) != plan["reference"]:
            raise ValueError("Checkpoint changed")
        item["sha256"] = checkpoint["sha256"]
        result = None
        for attempt in range(1 + len(list(root.glob("evaluation-*")))):
            folder = root / f"evaluation-{attempt}"
            if not folder.exists():
                try:
                    compare(folder, reference, policy, cases, stage=stage)
                except Exception as error:
                    item["detail"] = f"{type(error).__name__} {error}"
                    break
            if (folder / "comparison.json").exists():
                result = read(folder / "comparison.json")
                if result.get("decision") != "incomplete":
                    break
        if not result or result.get("decision") == "incomplete":
            item["reason"] = "incomplete"
            report["decision"] = "inspect"
            continue
        if (
            result["incumbent"]["sha256"] != plan["reference"]
            or result["candidate"]["sha256"] != item["sha256"]
        ):
            raise ValueError("Unmatched comparison")
        score, reason = rank(result, cases, stage)
        item["reason"] = reason
        if result.get("reason"):
            item["detail"] = result["reason"]
        if reason in ("inspect", "incomplete"):
            report["decision"] = "inspect"
        elif score is not None and score < best:
            best = score
            report["best"] = item["sha256"]
            if report["decision"] != "inspect":
                report["decision"] = "advance"
    if report["decision"] == "inspect":
        report["best"] = plan["reference"]
    write(path / "result.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--comparison", type=Path, help="transfer a previously accepted reference")
    parser.add_argument("--cases", type=int, nargs="+", required=True)
    parser.add_argument(
        "--candidate",
        dest="candidates",
        type=int,
        nargs=3,
        action="append",
        metavar=("SEED", "UPDATES", "SECONDS"),
        required=True,
    )
    parser.add_argument("--stage", choices=("reach", "mixed", "extract"), default="reach")
    print(json.dumps(queue(**vars(parser.parse_args()))))


if __name__ == "__main__":
    main()
