"""Locked tipping experiments, with lengths from the swing axis and lug tips in metres.
The ZX120 KA-EN200ID chart (printed pp. 5–7) is a separate, bucketless statics check.
"""

import re
from dataclasses import dataclass
from itertools import product

import mujoco as mj
import numpy as np

from hma.machine import kinematics as kin
from hma.machine import mass
from hma.world.balance import PAYLOAD_CENTRE, _bodies, _mesh_mass, _triangles, locked_mass
from hma.world.excavator import POSES, Excavator
from hma.world.physics import _STATE, _Cuda
from hma.world.support import _vector

_FRONT = mass.TUMBLER
_SIDE = (mass.GAUGE + mass.SHOE_WIDTH) / 2
_INNER = _SIDE - mass.SHOE_WIDTH
_BALL = 0.02


@dataclass(frozen=True)
class Case:
    pose: str
    side: bool
    ledge: float | None = None
    divisions: int = 4
    hz: int = 256
    clip: bool = True

    @property
    def edge(self):
        if self.ledge is not None:
            return self.ledge
        return _SIDE if self.side else _FRONT

    def supports(self):
        """Refine the front 720 mm or left shoe width, keeping the opposite end fixed."""
        if self.divisions not in (1, 2, 4) or self.hz not in (256, 512):
            raise ValueError("Expected 1, 2 or 4 divisions and 256 or 512 Hz")
        if self.side:
            if not _INNER <= self.edge <= _SIDE:
                raise ValueError("Side ledge must cross the left shoe")
            x = [-_FRONT, _FRONT]
            y = [-_SIDE, -_INNER, *np.linspace(_INNER, _SIDE, self.divisions + 1)]
        else:
            if not _FRONT / 2 <= self.edge <= _FRONT:
                raise ValueError("Front ledge must cross the forward end")
            x = [-_FRONT, -_FRONT / 2, 0, *np.linspace(_FRONT / 2, _FRONT, self.divisions + 1)]
            y = [-_SIDE, _SIDE]
        if self.clip and self.ledge is not None:
            stations = y if self.side else x
            stations[:] = [s for s in stations if s < self.edge - 1e-10] + [self.edge]
        return np.array(list(product(x, y)))


@dataclass(frozen=True)
class Release:
    kg: int
    seconds: float
    gap_m: float
    lifted: bool


@dataclass(frozen=True)
class Bracket:
    case: Case
    device: str
    load_m: tuple[float, float, float]
    predicted_kg: float
    last_support_m: float
    discrete_kg: float
    shell_kg: float
    centred_kg: float
    held: Release
    lifted: Release

    @property
    def error(self):
        return (self.held.kg + self.lifted.kg) / (2 * self.predicted_kg) - 1


def _model(case, supports, solid):
    centre = np.array([0.0, 0.0, -0.5])
    if case.ledge is not None:
        centre[int(case.side)] = case.ledge - 3
    contacts = "".join(
        f'<geom type="sphere" size="{_BALL}" pos="{x} {y} {_BALL}"/>' for x, y in supports
    )
    return mj.MjModel.from_xml_string(f"""
    <mujoco>
      <option timestep="{1 / case.hz}" cone="elliptic"/>
      <default><geom solref=".012 1"/></default>
      <worldbody>
        <geom type="box" size="3 3 .5" pos="{_vector(centre)}"/>
        <body>
          <freejoint/>
          <inertial mass="{solid.mass}" pos="{_vector(solid.com)}"
                    fullinertia="{_vector(mass.full_inertia(solid))}"/>
          {contacts}
        </body>
      </worldbody>
      <keyframe><key/></keyframe>
    </mujoco>""")


def _release(case, supports, solid, kg, device):
    model = _model(case, supports, solid)
    data = mj.MjData(model)
    gpu = None if device == "cpu" else _Cuda(model, device)
    if gpu is not None:
        gpu.reset()
    opposite = supports[:, 1] < 0 if case.side else supports[:, 0] == -_FRONT
    previous = 0.0
    for tick in range(1, 13):
        count = case.hz // 4
        if gpu is None:
            mj.mj_step(model, data, nstep=count)
        else:
            mj.mj_setState(model, data, gpu.step(count), _STATE)
        if data.time != tick / 4 or not np.isfinite(data.qpos).all():
            raise RuntimeError(f"Invalid state at {kg} kg in {case} on {device}")
        mj.mj_fwdPosition(model, data)
        gap = float(data.geom_xpos[1:, 2][opposite].min() - _BALL)
        if gap > 0.01 and gap > previous:
            return Release(kg, data.time, gap, True)
        previous = gap
    return Release(kg, data.time, gap, False)


def _shifts(rig, axis):
    """Changes to first moments (kg m) for two hypothetical upper structure variants."""
    tail = _triangles(rig.model, rig.model.geom("counterweight"))
    shell = _mesh_mass(mass.COUNTERWEIGHT_MASS, tail)
    filled = _mesh_mass(mass.COUNTERWEIGHT_MASS, tail, volume=True)
    along = rig.data.body("upper").xmat.reshape(3, 3)[axis]
    return shell.mass * (along @ (shell.com - filled.com)), 608 * 0.2 * along[1]


def bracket(case: Case, *, device="cpu", rig=None) -> Bracket:
    """Bisect independent releases from rest on the pad to a 4 kg interval."""
    if device != "cpu" and not re.fullmatch(r"cuda:[0-9]+", device):
        raise ValueError("Expected cpu or cuda:<index>")
    supports = case.supports()
    rig = rig or Excavator()
    axis = int(case.side)
    angles = np.radians((90 * axis, *POSES[case.pose][1:]))
    if not rig.pose(angles) or rig.below_grade:
        raise ValueError("Expected a clear above-ground pose")
    empty = locked_mass(rig.model, rig.data)
    bucket = rig.data.body("bucket")
    load = bucket.xpos + bucket.xmat.reshape(3, 3) @ PAYLOAD_CENTRE
    stations = supports[:, axis]
    last = stations[stations <= case.edge + 1e-12].max()

    def predict(edge, shift=0.0):
        return float((empty.mass * (edge - empty.com[axis]) - shift) / (load[axis] - edge))

    predicted = predict(case.edge)
    shell, centred = _shifts(rig, axis)

    def release(kg):
        solid = mass.combine([empty, mass.point(kg, load)])
        return _release(case, supports, solid, kg, device)

    low, high = release(0), release(8192)
    if low.lifted or not high.lifted:
        raise RuntimeError(f"No bracket for {case} on {device}: {low}, {high}")
    while high.kg - low.kg > 4:
        mid = release((low.kg + high.kg) // 2)
        if mid.lifted:
            high = mid
        else:
            low = mid
    return Bracket(
        case,
        device,
        tuple(map(float, load)),
        predicted,
        float(last),
        predict(last),
        predict(case.edge, shell),
        predict(case.edge, centred),
        low,
        high,
    )


def sweep(*, device="cpu", clip=True):
    """Yield every result, including early lifts at intermediate ledge placements."""
    rig = Excavator()
    for pose, side, hz in product(("Ready", "Reach"), (False, True), (256, 512)):
        start, stop = (mass.GAUGE / 2, _SIDE) if side else (0.75 * _FRONT, _FRONT)
        for divisions, ledge in product((1, 2, 4), (None, *np.linspace(start, stop, 9))):
            yield bracket(Case(pose, side, ledge, divisions, hz, clip), rig=rig, device=device)


@dataclass(frozen=True)
class ChartRow:
    height_m: float
    radius_m: float
    side: bool
    pin_radius_m: float
    rated_kg: int
    predicted_kg: float


def chart(*, side_line=mass.GAUGE / 2):
    """KA-EN200ID p. 7, 2.52 m arm, maximum reach. Omit starred hydraulic limits."""
    from hma.task.body import MAX_REACH

    rig = Excavator()
    arm = kin.JOINT_LIMITS["arm"][0]
    dx = kin.BOOM_LENGTH + kin.ARM_LENGTH * np.cos(arm)
    dz = kin.ARM_LENGTH * np.sin(arm)
    bucket = _bodies(rig.model)["bucket"]
    for height, (radius, front, side) in MAX_REACH.items():
        drop = kin.SWING_HEIGHT + kin.BOOM_PIVOT[2] - height
        boom = np.arcsin(drop / np.hypot(dx, dz)) - np.arctan2(dz, dx)
        for axis, (edge, rating) in enumerate(((_FRONT, front), (side_line, side))):
            if rating.startswith("*"):
                continue
            if not rig.pose((axis * np.pi / 2, boom, arm, 0)):
                raise RuntimeError(f"Unreachable pin height {height}")
            solid = locked_mass(rig.model, rig.data)
            wrist = rig.data.body("bucket")
            pin = wrist.xpos
            centre = pin + wrist.xmat.reshape(3, 3) @ bucket.com
            moment = solid.mass * (edge - solid.com[axis]) - bucket.mass * (edge - centre[axis])
            yield ChartRow(
                float(pin[2]),
                radius,
                bool(axis),
                float(np.linalg.norm(pin[:2])),
                int(rating),
                float(0.75 * moment / (pin[axis] - edge)),
            )
