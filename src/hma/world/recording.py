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


class Trace:
    def __init__(self, initial):
        self._prev_h = np.array(initial.ravel(), dtype=np.float32, copy=True)
        self._prev_c = np.zeros(self._prev_h.size, np.float32)
        self.frames, self.samples, self.cells, self.values = [], [], [], []
        self.cut_offsets, self.cut_cells, self.cut_kg = [0], [], []
        self.packets, self.slots, self.velocities = [], [], []
        self.offsets, self.starts = [0], [0]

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
        cut_kg=None,
    ):
        self.frames.append(np.concatenate((q, v, ctrl, inventory, loads, wrench)).astype(float))
        self.samples.append(oil.copy())
        if packets is None:
            ids = np.empty(0, np.int32)
            self.slots.append(ids)
            self.packets.append(np.empty((0, 4), np.float64))
            self.velocities.append(np.empty((0, 3), np.float64))
        else:
            ids = np.flatnonzero(packets[:, 3] > 0).astype(np.int32)
            self.slots.append(ids)
            if ids.size:
                self.packets.append(packets[ids])
                self.velocities.append(vel[ids])
            else:
                self.packets.append(np.empty((0, 4), np.float64))
                self.velocities.append(np.empty((0, 3), np.float64))
        self.starts.append(self.starts[-1] + len(ids))
        h = height.ravel()
        c = compaction.ravel()
        changed = np.flatnonzero((h != self._prev_h) | (c != self._prev_c)).astype(np.int32)
        self.cells.append(changed)
        if changed.size:
            hv = h[changed]
            cv = c[changed]
            self.values.append(np.column_stack((hv, cv)))
            self._prev_h[changed] = hv
            self._prev_c[changed] = cv
        else:
            self.values.append(np.empty((0, 2), np.float32))
        self.offsets.append(self.offsets[-1] + len(changed))
        if cut_kg is None:
            self.cut_cells.append(np.empty(0, np.int32))
            self.cut_kg.append(np.empty(0, np.float64))
            self.cut_offsets.append(self.cut_offsets[-1])
        else:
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
