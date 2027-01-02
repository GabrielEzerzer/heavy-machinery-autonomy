"""Sparse state evidence for one machine, independent of how its commands were chosen."""

import hashlib
import json
import subprocess
from importlib.metadata import version
from pathlib import Path

import numpy as np

SAMPLES = 16


def provenance(device):
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for directory in (root, root.parent / "machine"):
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
        resistance_includes_weight=False,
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
    """What changed in each frame, with the contact cells of every wide column that changed."""

    def __init__(self, initial):
        self.previous = np.stack((initial.ravel(), np.zeros(initial.size, np.float32)))
        self.parts = np.repeat(initial.reshape(-1, 1), SAMPLES, axis=1)
        self.frames, self.samples, self.cells, self.values = [], [], [], []
        self.contact = []
        self.cut_cells, self.cut_kg = [], []
        self.packets, self.slots, self.velocities = [], [], []

    def append(
        self,
        q,
        v,
        ctrl,
        oil,
        inventory,
        loads,
        wrench,
        height,
        compaction,
        packets,
        vel,
        cut_kg,
        parts=None,
    ):
        self.frames.append(np.concatenate((q, v, ctrl, inventory, loads, wrench)).astype(float))
        self.samples.append(oil.copy())
        ids = np.flatnonzero(packets[:, 3] > 0).astype(np.int32)
        self.slots.append(ids)
        self.packets.append(packets[ids])
        self.velocities.append(vel[ids])
        h, c = height.ravel(), compaction.ravel()
        moved = (self.previous[0] != h) | (self.previous[1] != c)
        if parts is not None:
            parts = parts.reshape(-1, SAMPLES)
            moved |= (self.parts != parts).any(axis=1)
        changed = np.flatnonzero(moved).astype(np.int32)
        values = np.column_stack((h[changed], c[changed]))
        self.previous[:, changed] = values.T
        self.cells.append(changed)
        self.values.append(values)
        if parts is not None:
            self.parts[changed] = parts[changed]
            self.contact.append(parts[changed])
        cut = np.flatnonzero(cut_kg).astype(np.int32)
        self.cut_cells.append(cut)
        self.cut_kg.append(cut_kg.ravel()[cut])

    def arrays(self, summary):
        def offsets(rows):
            return np.cumsum([0, *map(len, rows)])

        contact = (
            dict(parts=np.vstack(self.contact), lip_samples=4 * SAMPLES) if self.contact else {}
        )
        return dict(
            **contact,
            frames=self.frames,
            oil=self.samples,
            cells=np.concatenate(self.cells),
            values=np.vstack(self.values),
            offsets=offsets(self.cells),
            cut_offsets=offsets(self.cut_cells),
            cut_cells=np.concatenate(self.cut_cells),
            cut_kg=np.concatenate(self.cut_kg),
            particles=np.vstack(self.packets),
            packet_offsets=offsets(self.packets),
            slots=np.concatenate(self.slots),
            packet_velocity=np.vstack(self.velocities),
            summary=json.dumps(summary, allow_nan=False, sort_keys=True),
        )
