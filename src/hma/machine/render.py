"""Pin positions and frames that pose the drawn cylinders and bucket linkage, and a PNG writer."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import mujoco
import numpy as np

from hma.machine.cylinders import PINS, coupler

CYLINDERS = {"boom": ("boom_foot", "boom_rod"), "arm": ("arm_head", "arm_rod"),
             "bucket": ("bucket_head", "coupler")}


def _parts() -> list[tuple[str, str, str, str, str]]:
    out = []
    for name, (base, rod) in CYLINDERS.items():
        out.append((f"{name}_barrel", base, base, rod, "paint"))
        out.append((f"{name}_rod", rod, base, rod, "steel"))
    out.append(("side_link", "side_link", "side_link", "coupler", "paint"))
    out.append(("bucket_link", "link_pin", "link_pin", "coupler", "paint"))
    return out


PARTS = _parts()
ALONG_Z = {f"{name}_{piece}" for name in CYLINDERS for piece in ("barrel", "rod")}


def pin_positions(model: mujoco.MjModel, data: mujoco.MjData, prefix: str) -> dict[str, np.ndarray]:
    out = {}
    for name, (body, local) in PINS.items():
        b = model.body(prefix + body).id
        out[name] = data.xpos[b] + data.xmat[b].reshape(3, 3) @ local
    arm = model.body(prefix + "arm").id
    x, z = coupler(data.qpos[model.joint(prefix + "bucket").qposadr[0]])[0]
    out["coupler"] = data.xpos[arm] + data.xmat[arm].reshape(3, 3) @ np.array([x, 0.0, z])
    return out


def _frame(axis: np.ndarray, pin_axis: np.ndarray, along_z: bool) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    y = pin_axis - (pin_axis @ axis) * axis
    y /= np.linalg.norm(y)
    if along_z:
        return np.column_stack([np.cross(y, axis), y, axis])
    return np.column_stack([axis, y, np.cross(axis, y)])


def write_png(path: Path, rgb: np.ndarray) -> None:
    rgb = np.ascontiguousarray(rgb, np.uint8)
    height, width, channels = rgb.shape
    rows = np.concatenate([np.zeros((height, 1), np.uint8), rgb.reshape(height, -1)], axis=1)

    def chunk(kind: bytes, payload: bytes) -> bytes:
        body = kind + payload
        return struct.pack(">I", len(payload)) + body + struct.pack(">I", zlib.crc32(body))

    header = struct.pack(">IIBBBBB", width, height, 8, {3: 2, 4: 6}[channels], 0, 0, 0)
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                           + chunk(b"IDAT", zlib.compress(rows.tobytes(), 9)) + chunk(b"IEND", b""))
