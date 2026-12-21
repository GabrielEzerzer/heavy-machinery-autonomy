"""Inertial reaction of retained and departing soil. Cutting supplies weight."""

import numpy as np
import warp as wp

from hma.world.balance import PAYLOAD_CENTRE
from hma.world.flight import Launch

_CENTRE = wp.vec3(*PAYLOAD_CENTRE)
_OMEGA = 64.0


@wp.struct
class _Load:
    mass: float
    velocity: wp.vec3
    offset: wp.vec3


@wp.kernel
def _apply(
    pose: wp.array2d(dtype=wp.transform),
    velocity: wp.array2d(dtype=wp.spatial_vector),
    inventory: wp.array2d(dtype=wp.float64),
    wrench: wp.array2d(dtype=wp.spatial_vector),
    loads: wp.array(dtype=_Load),
    launches: wp.array(dtype=Launch),
    dt: float,
):
    w = wp.tid()
    r = wp.transform_vector(pose[w, 1], _CENTRE)
    load = loads[w]
    if launches:
        launch = launches[w]
        origin = wp.vec3d(wp.transform_get_translation(pose[w, 1]))
        incoming = launch.dumped * wp.vec3d(load.velocity)
        outgoing_moment = launch.angular - wp.cross(origin, launch.momentum)
        moment = wp.cross(wp.vec3d(r), incoming) - outgoing_moment
        torque = wp.vec3(moment / wp.float64(dt))
        reaction = wp.vec3((incoming - launch.momentum) / wp.float64(dt))
        wrench[w, 1] += wp.spatial_vector(torque, reaction)
        launches[w] = Launch()

    mass = float(inventory[w, 1])
    if mass == 0.0:
        loads[w] = _Load()
        return

    twist = velocity[w, 1]
    target = wp.spatial_bottom(twist) + wp.cross(wp.spatial_top(twist), r)
    retained = wp.min(load.mass, mass) / mass
    u = retained * load.velocity
    offset = retained * load.offset
    slip = target - u
    h = _OMEGA * dt
    gain = h * (2.0 + h)
    change = (gain * slip + (h * _OMEGA) * offset) / (1.0 + gain)
    load.mass = mass
    load.velocity = u + change
    load.offset = offset + dt * (slip - change)
    loads[w] = load
    force = (-mass / dt) * change
    wrench[w, 1] += wp.spatial_vector(wp.cross(r, force), force)


@wp.kernel
def _reset(mask: wp.array(dtype=wp.bool), loads: wp.array(dtype=_Load)):
    w = wp.tid()
    if mask[w]:
        loads[w] = _Load()


class Payload:
    """Backward Euler on a critically damped point mass. Incoming soil starts at rest."""

    def __init__(self, count, dt, device):
        self.count = count
        self.dt = dt
        self.device = wp.get_device(device)
        self._loads = wp.zeros(count, dtype=_Load, device=self.device)

    def apply(self, pose, velocity, inventory, wrench, flight=None):
        launches = None if flight is None else flight.launch
        wp.launch(
            _apply,
            self.count,
            [pose, velocity, inventory, wrench, self._loads, launches, self.dt],
            device=self.device,
        )

    def reset(self, mask=None):
        if mask is None:
            self._loads.zero_()
            return
        if mask.shape != (self.count,) or mask.dtype != np.bool_:
            raise ValueError("Expected one boolean per world")
        wp.launch(
            _reset,
            self.count,
            [wp.array(mask, dtype=wp.bool, device=self.device), self._loads],
            device=self.device,
        )
