"""Sparse state evidence for one machine, independent of how its commands were chosen."""

import hashlib
import json
import subprocess
from importlib.metadata import version
from pathlib import Path

import numpy as np


def provenance(device):
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for directory in (root, root.parent / "machine", root.parent / "hydraulics"):
        for path in sorted(directory.glob("*.py")):
            name = path.relative_to(root.parent).as_posix()
            digest.update(name.encode() + b"\0" + path.read_text(encoding="utf-8").encode())
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = "unknown"
    packages = ["mujoco", "numpy", "warp-lang"]
    if str(device) != "cpu":
        packages.append("mujoco-warp")
    return dict(
        revision=revision,
        source_sha256=digest.hexdigest(),
        versions=[f"{p}=={version(p)}" for p in packages],
        device=str(device),
    )


def read_provenance(data, *, required):
    device = data["device"].item() if "device" in data else "unknown"
    versions = data["versions"].tolist() if "versions" in data else []
    revision = data["revision"].item() if "revision" in data else None
    source = data["source_sha256"].item() if "source_sha256" in data else None
    if required and (
        not isinstance(source, str)
        or len(source) != 64
        or not revision
        or not versions
        or not isinstance(device, str)
        or not device.strip()
        or device == "unknown"
    ):
        raise ValueError("Missing recording provenance")
    return device, versions, revision, source


class Trace:
    def __init__(self, initial):
        self.previous = np.stack((initial.ravel(), np.zeros(initial.size, np.float32)))
        self.frames, self.samples, self.cells, self.values = [], [], [], []
        self.cut_offsets, self.cut_cells, self.cut_kg = [0], [], []
        self.packets, self.slots, self.velocities = [], [], []
        self.offsets, self.starts = [0], [0]

    def append(
        self, q, v, ctrl, oil, inventory, loads, wrench, height, compaction, packets, vel, cut_kg
    ):
        self.frames.append(np.concatenate((q, v, ctrl, inventory, loads, wrench)).astype(float))
        self.samples.append(oil.copy())
        ids = np.flatnonzero(packets[:, 3] > 0).astype(np.int32)
        self.slots.append(ids)
        self.packets.append(packets[ids])
        self.velocities.append(vel[ids])
        self.starts.append(self.starts[-1] + len(ids))
        h, c = height.ravel(), compaction.ravel()
        changed = np.flatnonzero((self.previous[0] != h) | (self.previous[1] != c)).astype(np.int32)
        values = np.column_stack((h[changed], c[changed]))
        self.previous[:, changed] = values.T
        self.cells.append(changed)
        self.values.append(values)
        self.offsets.append(self.offsets[-1] + len(changed))
        cut = np.flatnonzero(cut_kg).astype(np.int32)
        self.cut_cells.append(cut)
        self.cut_kg.append(cut_kg.ravel()[cut])
        self.cut_offsets.append(self.cut_offsets[-1] + len(cut))

    def arrays(self, summary):
        return dict(
            frames=self.frames,
            oil=self.samples,
            cells=np.concatenate(self.cells),
            values=np.vstack(self.values),
            offsets=self.offsets,
            cut_offsets=self.cut_offsets,
            cut_cells=np.concatenate(self.cut_cells),
            cut_kg=np.concatenate(self.cut_kg),
            particles=np.vstack(self.packets),
            packet_offsets=self.starts,
            slots=np.concatenate(self.slots),
            packet_velocity=np.vstack(self.velocities),
            summary=json.dumps(summary, allow_nan=False, sort_keys=True),
        )
