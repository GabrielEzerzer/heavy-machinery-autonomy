"""Prescribed bucket motion and a free wrist exchanging momentum with a point load."""

import os

import numpy as np
import pytest

from hma.world.balance import PAYLOAD_CENTRE

wp = pytest.importorskip("warp")


@pytest.fixture(params=["cpu", "cuda:0"] if os.environ.get("HMA_TEST_CUDA") == "1" else ["cpu"])
def device(request):
    return request.param


@pytest.fixture(params=[256, 512])
def rig(request, device):
    return Wrist(request.param, device)


class Wrist:
    def __init__(self, hz, device):
        from hma.world.payload import Payload

        self.dt = 1 / hz
        self.payload = Payload(3, self.dt, device)
        self.pose = wp.zeros((3, 2), dtype=wp.transform, device=device)
        self.twist = wp.zeros((3, 2), dtype=wp.spatial_vector, device=device)
        self.inventory = wp.zeros((3, 4), dtype=wp.float64, device=device)
        self.wrench = wp.zeros_like(self.twist)
        self.graph = None
        if self.payload.device.is_cuda:
            with wp.ScopedCapture(device=device) as capture:
                self.apply()
            self.graph = capture.graph

    def apply(self):
        self.payload.apply(self.pose, self.twist, self.inventory, self.wrench)

    def step(self, mass, speed=0, angle=0, omega=0, initial=0):
        pose = np.zeros((3, 2, 7), np.float32)
        pose[:, 1, 4] = np.sin(angle / 2)
        pose[:, 1, 6] = np.cos(angle / 2)
        twist = np.zeros((3, 2, 6), np.float32)
        twist[:, 1, 1] = omega
        twist[:, 1, 3:] = speed
        inventory = np.zeros((3, 4))
        inventory[:, 1] = mass
        self.pose.assign(pose)
        self.twist.assign(twist)
        self.inventory.assign(inventory)
        self.wrench.fill_(wp.spatial_vector(initial))
        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.apply()
        return self.wrench.numpy()[:, 1].copy()


def test_acceleration_adds_only_inertia_at_wrist(rig):
    masses = np.array([0, 100, 720])
    acceleration = np.array([1.5, -2, 0.3])
    for i in range(round(0.3 / rig.dt)):
        result = rig.step(masses, acceleration * (i * rig.dt), initial=12.0)
    force = -masses[:, None] * acceleration
    torque = np.cross(PAYLOAD_CENTRE, force)
    np.testing.assert_allclose(result, 12 + np.c_[torque, force], atol=0.02)
    np.testing.assert_array_equal(rig.wrench.numpy()[:, 0], 12)


def test_rotating_load_work_and_centripetal_force(rig):
    mass = 720
    angle = work = 0.0
    for i in range(round(1 / rig.dt) + 1):
        omega = 2 * min(i * rig.dt / 0.75, 1)
        angle += omega * rig.dt
        result = rig.step(mass, angle=angle, omega=omega)[0]
        work -= result[1] * omega * rig.dt
    x, _, z = PAYLOAD_CENTRE
    midpoint = angle - 0.5 * omega * rig.dt
    c, s = np.cos(midpoint), np.sin(midpoint)
    radius = np.array([c * x + s * z, 0, c * z - s * x])
    np.testing.assert_allclose(result[3:], mass * omega**2 * radius, atol=2)
    assert np.linalg.norm(result[:3]) < 0.005 * mass * omega**2 * (radius @ radius)
    kinetic = 0.5 * mass * omega**2 * (radius @ radius)
    assert kinetic <= work <= 1.02 * kinetic


def test_capture_impulse_and_no_recoil_on_release(rig):
    speed = np.array([1, 0, -0.5])
    for mass, captured in [(180, 180), (720, 540), (90, 0), (0, 0)]:
        forces = np.array([rig.step(mass, speed)[0, 3:] for _ in range(round(0.35 / rig.dt))])
        np.testing.assert_allclose(forces.sum(axis=0) * rig.dt, -captured * speed, atol=0.002)
        assert np.max(np.abs(forces)) * rig.dt <= 0.4 * captured + 0.002
        np.testing.assert_allclose(forces[-1], 0, atol=0.03)


def test_release_during_capture_removes_only_departing_share(rig):
    speed = [0, 0, 1]
    first = rig.step(720, speed)
    remaining = rig.step([720, 360, 0], speed)
    np.testing.assert_allclose(remaining[1], 0.5 * remaining[0])
    np.testing.assert_array_equal(remaining[2], 0)
    np.testing.assert_array_equal(rig.step(720, speed)[2], first[2])


def test_full_load_on_light_free_wrist_conserves_momentum(rig):
    wrist = 400
    masses = np.array([0, 360, 720])
    speed = np.zeros((3, 3))
    speed[:, 0] = 1
    for _ in range(round(0.35 / rig.dt)):
        force = rig.step(masses, speed)[:, 3:]
        speed += force * (rig.dt / wrist)
        assert np.max(np.abs(speed)) <= 1
    np.testing.assert_allclose(speed[:, 0], wrist / (wrist + masses), atol=1e-6)


def test_reset_isolates_worlds_and_clears_coupling(rig):
    first = rig.step(720, [1, 0, 0])
    rig.payload.reset(np.array([True, False, False]))
    after = rig.step(720, [1, 0, 0])
    np.testing.assert_array_equal(after[0], first[0])
    np.testing.assert_array_equal(after[1], after[2])
    assert after[1, 3] != after[0, 3]
    rig.payload.reset()
    np.testing.assert_array_equal(rig.step(720, [1, 0, 0]), first)
    np.testing.assert_array_equal(rig.step(720, [1, 0, 0])[1:], after[1:])
    with pytest.raises(ValueError):
        rig.payload.reset(np.ones(3))


@pytest.fixture
def discharge(device):
    from hma.world.payload import Payload
    from test_world_cutting import Bed

    bed = Bed(device, count=3, dx=0.1)
    payload = Payload(3, bed.tool.dt, device)

    def apply():
        payload.apply(bed.pose, bed.v, bed.tool.inventory, bed.f, flight=bed.tool._flight)

    graph = None
    if payload.device.is_cuda:
        with wp.ScopedCapture(device=device) as capture:
            apply()
        graph = capture.graph

    def react():
        before = bed.f.numpy()[:, 1].astype(float)
        if graph:
            wp.capture_launch(graph)
        else:
            apply()
        return (bed.f.numpy()[:, 1] - before) * bed.tool.dt

    return bed, react


def test_dump_impulse_and_work_in_translating_frames(discharge):
    bed, react = discharge
    dt = bed.tool.dt
    outlet = np.array([-0.4, 0, -0.68])
    direction = outlet / np.linalg.norm(outlet)
    speed = np.array([0, 2, -2])[:, None] * direction
    bed.tool.inventory.assign(np.tile([720.0, 720, 0, 0], (3, 1)))
    bed.step(0, 5, velocity=speed)
    for _ in range(24):
        bed.f.zero_()
        react()
    impulse = np.zeros((3, 6))
    for i in range(24):
        bed.step(speed[:, 0] * i * dt, 5 + speed[:, 2] * i * dt, pitch=90, velocity=speed)
        impulse += react()
    bed.tool.check()
    np.testing.assert_array_equal(bed.tool.inventory.numpy()[:, 1], 0)
    friction = 720 * 9.81 * 0.4 * np.tan(np.pi / 6)
    drop = 720 * 9.81 * 0.68
    relative = direction * np.sqrt(2 * (drop - friction) / 720)
    momentum = 720 * (relative + speed)
    angular = np.cross([0, 0, -1.23], momentum)
    inherited = 720 * speed
    np.testing.assert_allclose(impulse[:, 3:] + momentum, inherited, atol=0.002)
    np.testing.assert_allclose(
        impulse[:, :3] + angular, np.cross([0.4, 0, -0.55], inherited), atol=0.002
    )
    kinetic = ((momentum**2 - inherited**2) / (2 * 720)).sum(axis=1)
    work = -(impulse[:, 3:] * speed).sum(axis=1)
    np.testing.assert_allclose(kinetic - work, drop - friction, atol=0.004)


@pytest.mark.parametrize(
    "pitch,arm,omega,translation",
    [
        (0, (0.55, 0, 0.4), (0, 1, 0), (0, 0, 0)),
        (90, (0.4, 0, -0.55), (0, 0, 1.3), (0, 6.5, 0)),
    ],
)
def test_rotating_discharge_cannot_gain_energy(discharge, pitch, arm, omega, translation):
    bed, react = discharge
    bed.step(0, 4, pitch=pitch, velocity=translation, omega=omega)
    bed.tool.inventory.assign(np.tile([1.0, 1, 0, 0], (3, 1)))
    for _ in range(24):
        bed.f.zero_()
        react()
    bed.step(0, 4, pitch=pitch, velocity=translation, omega=omega)
    impulse = react()
    before = np.linalg.norm(translation + np.cross(omega, arm)) ** 2 / 2
    origin = bed.pose.numpy()[:, 1, 2] + arm[2]
    packet = bed.tool.particles.numpy()[:, 2:5]
    speed = bed.tool._flight.velocity.numpy()[:, 2:5]
    np.testing.assert_allclose(packet[:, :, 3].sum(1), 1)
    after = 0.5 * (speed**2).sum(2) + 9.81 * (packet[:, :, 2] - origin[:, None])
    excess = (after * packet[:, :, 3]).sum(1) - before + impulse @ np.r_[omega, translation]
    assert excess.max() <= 1e-5


def test_twisting_dump_uses_prior_load_velocity_and_each_packet_arm(discharge):
    bed, react = discharge
    bed.tool.inventory.assign(np.tile([10.0, 10, 0, 0], (3, 1)))
    bed.step(1, 2, velocity=(1, 0, -0.5))
    incoming = -react()[:, 3:]
    bed.step(1, 2, pitch=90, velocity=(0.5, 0, 0.75), omega=(0, 0.5, 1))
    reaction = react()
    bed.tool.check()
    dt = bed.tool.dt
    packets = bed.tool.particles.numpy()[:, 2:5]
    gravity = np.array([0, 0, -9.81])
    velocity = bed.tool._flight.velocity.numpy()[:, 2:5] - dt * gravity
    position = packets[:, :, :3] - dt * (velocity + 0.5 * dt * gravity)
    arm = position - bed.pose.numpy()[:, 1:2, :3]
    momentum = packets[:, :, 3:] * velocity
    np.testing.assert_allclose(reaction[:, 3:] + momentum.sum(axis=1), incoming, atol=1e-5)
    np.testing.assert_allclose(
        reaction[:, :3] + np.cross(arm, momentum).sum(axis=1),
        np.cross([0.4, 0, -0.55], incoming),
        atol=1e-5,
    )
    np.testing.assert_array_equal(react(), 0)
    bed.step(1, 2, pitch=90)
    np.testing.assert_array_equal(react(), 0)


def test_spill_from_rest_reacts_even_on_immediate_impact_and_clears_on_reset(discharge):
    bed, react = discharge
    bed.step(0, -0.2)
    bed.step(0.1, -0.2, velocity=(1, 0, 0))
    bed.tool.check()
    spill = bed.tool.inventory.numpy()[:, 2].copy()
    assert np.all(spill > 0)
    np.testing.assert_array_equal(bed.tool.airborne.numpy(), 0)
    bed.tool.reset(np.array([True, False, False]))
    impulse = react()
    np.testing.assert_array_equal(impulse[0], 0)
    reaction = -spill[1:, None] * np.array([1, 0, 0])
    cutter = np.array([-1.02, 0, -1.12]) / np.sqrt(2)
    np.testing.assert_allclose(impulse[1:, 3:], reaction, atol=1e-5)
    np.testing.assert_allclose(impulse[1:, :3], np.cross(cutter, reaction), atol=1e-5)
    bed.step(0.2, -0.2, velocity=(1, 0, 0))
    assert np.all(bed.tool.inventory.numpy()[1:, 2] > spill[1:])
    bed.step(0.2, -0.2)
    np.testing.assert_array_equal(react(), 0)
