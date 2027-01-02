"""The step written for this machine gives every bit of what the general engine gives."""

import gc
import weakref
from dataclasses import is_dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from hma.world.scenario import Scenario
from hma.world.trials import Trials
from hma.world.worlds import Worlds

pytestmark = pytest.mark.cuda

SITES = 64
ORDER_VARIES = {"moment_rowadr", "moment_colind"}


def _states(model, rng):
    """Poses some of whose joints are past their travel, with speeds, loads and torques."""
    q = model.key_qpos[0] + rng.normal(0, 0.2, (SITES, model.nq))
    limited = np.flatnonzero(model.jnt_limited)
    low, high = model.jnt_range[limited].T
    share = rng.uniform(-0.05, 1.05, (SITES, limited.size))
    q[:, model.jnt_qposadr[limited]] = low + (high - low) * share
    wrench = np.zeros((SITES, model.nbody, 6))
    wrench[:, 5] = rng.normal(0, 2e4, (SITES, 6))
    held = rng.normal(0, 1, (SITES, model.nmocap, 7))
    return dict(
        qpos=q,
        qvel=rng.normal(0, 1, (SITES, model.nv)),
        qacc_warmstart=rng.normal(0, 5, (SITES, model.nv)),
        qfrc_applied=rng.normal(0, 2e4, (SITES, model.nv)),
        xfrc_applied=wrench,
        ctrl=rng.normal(0, 1e4, (SITES, model.nu)),
        mocap_pos=held[:, :, :3],
        mocap_quat=held[:, :, 3:] / np.linalg.norm(held[:, :, 3:], axis=2, keepdims=True),
    )


def _arrays(data, prefix=""):
    import warp as wp

    for name, value in vars(data).items():
        if isinstance(value, wp.array) and value.size and name not in ORDER_VARIES:
            yield prefix + name, value.numpy()
        elif is_dataclass(value):
            yield from _arrays(value, f"{prefix}{name}.")


def _machine(model):
    import mujoco_warp as mjw

    m = mjw.put_model(model)
    m.opt.deterministic = mjw.DeterminismType.CONTACTS | mjw.DeterminismType.CONSTRAINT
    rows = model.neq + model.nv + model.njnt
    m.block_dim.linesearch_iterative = -(-rows // 32) * 32
    return m, rows


def _joined(model, m, d):
    from hma.world.batch import Batch

    return Batch._joined(SimpleNamespace(_collides=False, count=SITES, model=model, m=m, d=d))


@pytest.mark.parametrize("hz", [256, 512])
def test_every_array_matches_the_engine(hz):
    import mujoco_warp as mjw
    import warp as wp

    model = Trials(1, device="cpu", dx=0.1, hz=hz, material="sand").model
    with wp.ScopedDevice("cuda:0"):
        m, rows = _machine(model)
        states = _states(model, np.random.default_rng(hz))
        engine, ours = (
            mjw.make_data(model, nworld=SITES, nconmax=128, njmax=rows) for _ in range(2)
        )
        for d in (engine, ours):
            for name, values in states.items():
                getattr(d, name).assign(values.astype(np.float32))
            mjw.fwd_kinematics(m, d)
        joined, iterations = _joined(model, m, ours), 0
        for _ in range(4):
            mjw.step1(m, engine)
            mjw.step2(m, engine)
            with joined:
                mjw.step1(m, ours)
                mjw.step2(m, ours)
            same = dict(_arrays(ours))
            for name, values in _arrays(engine):
                assert values.tobytes() == same[name].tobytes(), name
            iterations = max(iterations, engine.solver_niter.numpy().max())
        assert np.isfinite(engine.qacc.numpy()).all()
        assert engine.nefc.numpy().max() > model.neq and iterations > 1


@pytest.mark.parametrize(
    "field, value",
    [
        ("dof_frictionloss", 1.0),
        ("jnt_stiffness", 1.0),
        ("body_gravcomp", 1.0),
        ("actuator_gear", 2.0),
        ("actuator_ctrllimited", True),
    ],
)
def test_another_machine_is_refused(field, value):
    import mujoco_warp as mjw
    import warp as wp

    model = Trials(1, device="cpu", dx=0.1, hz=256, material="sand").model
    getattr(model, field)[-1] = value
    with wp.ScopedDevice("cuda:0"):
        m, rows = _machine(model)
        d = mjw.make_data(model, nworld=SITES, nconmax=128, njmax=rows)
        with pytest.raises(ValueError, match="Expected"):
            _joined(model, m, d)


def test_a_recorded_step_owns_what_it_reads(monkeypatch):
    from hma.world import batch

    tables = []

    class Watched(batch.Newton):
        def __init__(self, *args):
            super().__init__(*args)
            tables.append(weakref.ref(self.places))

    monkeypatch.setattr(batch, "Newton", Watched)
    job = Scenario(7, sensor_seed=7)
    env = Worlds(1, dx=0.1)
    env.reset({0: job})
    env.step(job.commands()[:1])
    gc.collect()
    assert tables and all(table() is not None for table in tables)
    env.close()
