"""Run a repeatable physical comparison, or a campaign of matched movement challenges."""

import argparse
import hashlib
import json
import sys
from contextlib import contextmanager, redirect_stdout
from pathlib import Path

import numpy as np

from hma.machine.model import ASSETS
from hma.world.articulation import articulated_model
from hma.world.challenge import interrupted
from hma.world.cycle import _signature
from hma.world.dig import Dig
from hma.world.exchanges import exchanges
from hma.world.experiment import run
from hma.world.material import SOILS
from hma.world.monitor import Audit
from hma.world.recording import provenance
from hma.world.scenario import Scenario
from hma.world.trials import Trials, read_inputs
from hma.world.verify import _compare, _flight, verify


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _challenge(path):
    """Collapse a single frame of an established stream without changing the inventory."""
    w = Dig(replay=path)
    starts = w._packet_offsets
    frame = int(np.argmax(np.diff(starts)))
    points = w._packets[starts[frame] : starts[frame + 1]]
    if len(points) < 2:
        raise ValueError("No discharge to challenge")
    points[:, :3] = np.average(points[:, :3], axis=0, weights=points[:, 3])
    errors = []
    _flight(w, errors)
    if f"Ballistic discontinuity at frame {frame}" not in errors:
        raise ValueError(f"Missed collapsed stream at frame {frame}")
    return frame


def _trial(path, device, dx, seed):
    job = Scenario(seed, "validation")
    env = Trials(device=device, dx=dx)
    driver = interrupted(job.specification())
    try:
        env.reset([job], record=True)
        action = next(driver)
        while True:
            (observation,) = env.step([action])
            try:
                action = driver.send(observation)
            except StopIteration:
                break
        env.finish()
    except RuntimeError as e:
        raise RuntimeError(f"Trial at decision {len(env._actions)} - {e}") from e
    finally:
        env.close()
        env.save_inputs(path)
    report = verify(path)
    if not report["failures"]:
        if min(report["final"][key] for key in ("carried_kg", "airborne_kg", "released_kg")) <= 0.1:
            report["failures"].append("Interrupted pour did not retain and release soil")
        else:
            report["rejected_control_frame"] = _challenge(path)
    return report


def _batch(path, device, material, seed):
    jobs = [Scenario(seed + i, "validation", material) for i in range(6)]
    actions = np.stack([job.commands(challenge=True) for job in jobs], axis=1)
    results = []
    width = 1 if device == "cpu" else len(jobs)
    env = Trials(count=width, device=device, material=material, dx=0.1)
    files = {}
    for i in range(0, len(jobs), width):
        archive = path.with_name(f"{path.stem}-{i}.npz")
        try:
            result = run(env, jobs[i : i + width], actions[:, i : i + width])
            results.extend(result["results"])
        except RuntimeError as e:
            raise RuntimeError(f"Batch {i} at decision {len(env._actions)} - {e}") from e
        finally:
            env.close()
            env.save_inputs(archive)
        files[archive.name] = _digest(archive)
    return dict(
        results=results,
        inputs=files,
        intervals=70 * len(jobs),
        inspect_wall=any(r["inspect_contact"] for r in results),
        failures=[],
    )


def _cases(profile):
    if profile == "campaign":
        return [(soil, 0.1, 256) for soil in SOILS]
    settings = (
        [(0.1, 256)]
        if profile == "smoke"
        else [(0.025, 256), (0.025, 1024), (0.025, 512), (0.05, 256)]
    )
    return [
        (kind, dx, hz)
        for dx, hz in settings
        for kind in ("reference", "interrupted")
        if kind == "reference" or hz == 256
    ]


def _measure(path, kind, device, dx, hz, seed):
    if kind in SOILS:
        return _batch(path, device, kind, seed)
    if kind == "interrupted":
        return _trial(path, device, dx, seed)
    result = exchanges(dx, hz)
    world = Dig(device=device, dx=dx, hz=hz)
    world.monitor.audit = Audit(world.terrain)
    try:
        world.record(path)
    except RuntimeError as e:
        raise RuntimeError(f"Reference at frame {world.index} - {e}") from e
    del world
    report = verify(path)
    report["exchanges"] = result
    report["failures"].extend(result["failures"])
    if not report["failures"]:
        report["rejected_control_frame"] = _challenge(path)
    return report


def _receipt_hash(result):
    return hashlib.sha256(json.dumps(result, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _asset_hash():
    digest = hashlib.sha256()
    for path in sorted(ASSETS.iterdir()):
        if path.suffix in (".obj", ".xml"):
            digest.update(path.name.encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _check_evidence(path, result, kind, device, dx, hz):
    if kind in SOILS:
        files = result["inputs"]
        width = 1 if device == "cpu" else 6
        expected = {f"{path.stem}-{i}.npz" for i in range(0, 6, width)}
        if set(files) != expected or len(result["results"]) != 6:
            raise ValueError(f"{path.stem} incomplete batch")
    else:
        files = {path.name: result["sha256"]}
    if any(_digest(path.with_name(key)) != value for key, value in files.items()):
        raise ValueError(f"{path.stem} evidence changed")
    model = articulated_model(tracks=True, soil_dx=dx)
    model.opt.timestep = 1 / hz
    signature = _signature(model)
    if kind in SOILS:
        for key in files:
            config, *_ = read_inputs(path.with_name(key))
            if config["expected_model"] != signature:
                raise ValueError(f"{key} uses a different machine model")
    else:
        if result["model_sha256"] != signature:
            raise ValueError(f"{path.stem} uses a different machine model")
        if result.get("resistance_includes_weight") is not False:
            raise ValueError(f"{path.stem} requires a peak without carried weight")


def _unfinished(attempt, identity):
    try:
        with attempt.open(encoding="utf-8") as f:
            if json.loads(f.readline()) != identity:
                raise ValueError(f"{attempt.stem} belongs to a different run")
            error = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(
            "Attempt interrupted or still running, no cause recorded. Use a new directory"
        ) from e
    if error["failed"]:
        raise RuntimeError(error["reason"])
    raise ValueError(error["reason"])


@contextmanager
def _record_attempt(attempt, identity):
    with attempt.open("x", encoding="utf-8") as f:
        print(json.dumps(identity), file=f, flush=True)
        try:
            yield
        except (Exception, KeyboardInterrupt, SystemExit) as e:
            reason = str(e)
            if isinstance(e, (KeyboardInterrupt, SystemExit)):
                reason = f"Interrupted by {type(e).__name__} {reason}".rstrip()
            json.dump(dict(failed=isinstance(e, RuntimeError), reason=reason), f)
            raise
    attempt.unlink()


def _checkpoint(folder, name, identity, kind, dx, hz):
    path = folder / f"{name}.npz"
    receipt = path.with_suffix(".json")
    attempt = path.with_suffix(".attempt")
    if _asset_hash() != identity.get("assets_sha256"):
        raise ValueError(f"{name} machine assets changed")
    if attempt.exists():
        _unfinished(attempt, identity)
    if receipt.exists():
        saved = json.loads(receipt.read_text(encoding="utf-8"))
        if saved["identity"] != identity:
            raise ValueError(f"{name} belongs to a different run")
        result = saved["result"]
        if _receipt_hash(result) != saved["result_sha256"]:
            raise ValueError(f"{name} result changed")
        _check_evidence(path, result, kind, identity["device"], dx, hz)
        return result
    if path.exists() or (kind in SOILS and any(folder.glob(f"{name}-*.npz"))):
        raise ValueError("Unfinished evidence exists, preserve it and use a new directory")
    with _record_attempt(attempt, identity):
        result = _measure(path, kind, identity["device"], dx, hz, identity["seed"])
        if provenance(identity["device"])["source_sha256"] != identity["source_sha256"]:
            raise ValueError("Source changed during run")
        if _asset_hash() != identity["assets_sha256"]:
            raise ValueError(f"{name} machine assets changed")
        _check_evidence(path, result, kind, identity["device"], dx, hz)
        with receipt.open("x", encoding="utf-8") as f:
            json.dump(
                dict(identity=identity, result=result, result_sha256=_receipt_hash(result)),
                f,
                allow_nan=False,
            )
    return result


def qualify(folder, profile, device, seed):
    folder.mkdir(parents=True, exist_ok=True)
    identity = dict(**provenance(device), assets_sha256=_asset_hash(), seed=seed, profile=profile)
    reports = {}
    failures = []
    inspect = []
    missing = []
    for kind, dx, hz in _cases(profile):
        name = f"{kind}-{hz}-{round(dx * 1000)}"
        print(name, file=sys.stderr, flush=True)
        try:
            report = _checkpoint(folder, name, identity, kind, dx, hz)
        except RuntimeError as e:
            failures.append(f"{name} failed during execution - {e}")
            continue
        except (ValueError, OSError, KeyError, TypeError) as e:
            missing.append(f"{name} · {e}")
            continue
        reports[name] = report
        failures.extend(f"{name} · {message}" for message in report["failures"])
        if report["inspect_wall"]:
            inspect.append(name)
    comparisons = {}
    if not (missing or failures or inspect) and profile == "candidate":
        first, *rest = [key for key in reports if key.startswith("reference-")]
        for key in rest:
            coarse, fine = (
                (key, first) if reports[key]["cell_m"] > reports[first]["cell_m"] else (first, key)
            )
            compared = dict(reports[coarse], failures=[])
            _compare(compared, reports[fine])
            comparisons[key] = compared["relative_change"]
            failures.extend(f"{key} · {msg}" for msg in compared["failures"])
        trial = [r for key, r in reports.items() if key.startswith("interrupted-")]
        fine, coarse = trial
        changes = {}
        for key in ("cut_kg", "released_kg", "carried_kg", "positive_work_j", "peak_resistance_n"):
            a, b = (r["monitor"][key] for r in (fine, coarse))
            if a <= 0 or b <= 0:
                failures.append(f"Missing interrupted trial {key}")
                continue
            changes[key] = b / a - 1
            if abs(changes[key]) > (0.2 if key == "peak_resistance_n" else 0.1):
                failures.append(f"Interrupted trial {key} outside comparison tolerance")
        comparisons["interrupted-256-50"] = changes
    status = (
        "incomplete" if missing else "failed" if failures else "inspect" if inspect else "passed"
    )
    return dict(
        **identity,
        status=status,
        cases={name: report.get("inputs") or report["sha256"] for name, report in reports.items()},
        split="validation",
        streams=dict(site=0, relief=1, motion=2, challenge=3, instruments=10),
        intervals=sum(r.get("intervals", 0) for r in reports.values()),
        missing=missing,
        failures=failures,
        inspect=inspect,
        comparisons=comparisons,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, help="new evidence directory or unchanged run to resume"
    )
    parser.add_argument("--profile", choices=("smoke", "candidate", "campaign"), default="smoke")
    parser.add_argument("--seed", type=int, default=83)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        result = qualify(args.folder, args.profile, args.device, args.seed)
    print(json.dumps(result, indent=2, allow_nan=False))
    if result["status"] != "passed":
        parser.exit(1)


if __name__ == "__main__":
    main()
