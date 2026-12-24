"""The 12 t class excavator: joints, ratings, masses and bucket-tip kinematics."""

from hma.machine.kinematics import JOINT_LIMITS, forward_kinematics, inverse_kinematics
from hma.machine.model import BODY_NAMES, JOINT_NAMES

__all__ = [
    "BODY_NAMES",
    "JOINT_LIMITS",
    "JOINT_NAMES",
    "forward_kinematics",
    "inverse_kinematics",
]
