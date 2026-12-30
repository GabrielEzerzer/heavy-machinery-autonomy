"""Run one probe and leave a receipt of exactly what ran.

    python receipt.py RECEIPT.json SOURCE REVISION -- PROBE.py ARGUMENT ...

SOURCE is a checkout holding the simulator at REVISION. The receipt has every file of the simulator and of these
probes that Python really loaded, matched to its Git blob, the state of both checkouts before and after, versions,
settings, and digests of the files read and written. A dirty checkout, another revision, a file loaded from
elsewhere or a blob that does not match fails the run.
"""

import hashlib
import json
import os
import platform
import runpy
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

SETTINGS = ("CUDA_VISIBLE_DEVICES", "WARP_CACHE_PATH", "PYTHONPATH", "HMA_TEST_CUDA")


def git(folder, *words):
    return subprocess.check_output(["git", "-C", str(folder), *words], text=True).strip()


def state(folder):
    return dict(
        revision=git(folder, "rev-parse", "HEAD"), changes=git(folder, "status", "--porcelain")
    )


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def blobs(folder):
    rows = (row.split(None, 3) for row in git(folder, "ls-tree", "-r", "HEAD").splitlines())
    return {name: blob for _, _, blob, name in rows}


def matches(path, blob):
    raw = path.read_bytes()
    return any(
        hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == blob
        for data in (raw, raw.replace(b"\r\n", b"\n"))
    )


def files(words):
    return {w: digest(w) for w in words if Path(w).is_file()}


def loaded():
    names = [getattr(m, "__file__", None) for k, m in sys.modules.items() if k != "__main__"]
    return {Path(n).resolve() for n in names if n and "site-packages" not in n}


def main(receipt, source, revision, probe, *words):
    receipt, source, here = Path(receipt), Path(source).resolve(), Path(__file__).resolve().parent
    if receipt.exists():
        raise SystemExit("choose a new receipt")
    roots = dict(simulator=source, probes=here.parent)
    before = {name: state(root) for name, root in roots.items()}
    if before["simulator"]["revision"] != revision or any(s["changes"] for s in before.values()):
        raise SystemExit(f"not a clean {revision}: {before}")
    sys.path[:0] = [str(source / "src"), str(here)]
    sys.argv = [str(here / probe), *words]
    began, inputs = time.time(), files(words)
    runpy.run_path(sys.argv[0], run_name="__main__")
    faults, used = [], {}
    trees = {name: blobs(root) for name, root in roots.items()}
    for path in sorted({here / probe, Path(__file__).resolve(), *loaded()}):
        where = "simulator" if "hma" in path.parts else "probes" if path.parent == here else None
        if where is None:
            continue
        root = roots[where]
        name = path.relative_to(root).as_posix() if path.is_relative_to(root) else None
        blob = trees[where].get(name)
        if blob is None or not matches(path, blob):
            faults.append(f"{path} is not in {before[where]['revision']}")
        used[name or str(path)] = blob
    assets = {
        n: b
        for n, b in trees["simulator"].items()
        if n.startswith("src/hma/") and not n.endswith(".py")
    }
    faults += [f"changed {n}" for n, b in assets.items() if not matches(source / n, b)]
    if not any(name.startswith("src/hma/world/") for name in used):
        faults.append("the simulator was not loaded")
    after = {name: state(root) for name, root in roots.items()}
    if after != before:
        faults.append("a checkout changed during the run")
    record = dict(
        started=time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(began)),
        seconds=round(time.time() - began, 1),
        probe=probe,
        arguments=words,
        checkouts=before,
        loaded=used,
        assets=hashlib.sha256(json.dumps(assets, sort_keys=True).encode()).hexdigest(),
        python=platform.python_version(),
        versions={p: version(p) for p in ("numpy", "mujoco", "warp-lang")},
        environment={k: os.environ.get(k) for k in SETTINGS},
        inputs=inputs,
        outputs={k: v for k, v in files(words).items() if inputs.get(k) != v},
        faults=faults,
    )
    receipt.write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(f"receipt {receipt.name}: {len(used)} files match Git, faults {faults}")
    if faults:
        raise SystemExit(1)


if __name__ == "__main__":
    cut = sys.argv.index("--")
    main(*sys.argv[1:cut], *sys.argv[cut + 1 :])
