"""Pin positions and frames that pose the drawn cylinders and bucket linkage, and a PNG writer."""

from __future__ import annotations

import math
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
SEATS = {name: (body, np.array(local)) for name, (body, local) in PINS.items()}
ALONG_Z = {f"{name}_{piece}" for name in CYLINDERS for piece in ("barrel", "rod")}


def pin_positions(model: mujoco.MjModel, data: mujoco.MjData, prefix: str) -> dict[str, np.ndarray]:
    places, turns = data.xpos, data.xmat
    ids = {name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, prefix + name)
           for name in ("upper", "boom", "arm", "bucket")}
    frames = {name: (places[b], turns[b].reshape(3, 3)) for name, b in ids.items()}
    x, z = coupler(data.qpos[model.joint(prefix + "bucket").qposadr[0]])[0]
    pins = SEATS | {"coupler": ("arm", np.array([x, 0.0, z]))}
    return {name: frames[body][0] + frames[body][1] @ local for name, (body, local) in pins.items()}


def _cross(a: list[float], b: list[float]) -> list[float]:
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _frame(axis: np.ndarray, pin_axis: np.ndarray, along_z: bool) -> np.ndarray:
    axis = axis / math.sqrt(axis @ axis)
    y = pin_axis - (pin_axis @ axis) * axis
    y /= math.sqrt(y @ y)
    a, b = axis.tolist(), y.tolist()
    columns = (_cross(b, a), b, a) if along_z else (a, b, _cross(a, b))
    return np.array(columns).T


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
