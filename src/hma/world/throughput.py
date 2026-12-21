"""CUDA timing proxy for a 32 Hz controller. The supplied commands drive every step."""

from time import perf_counter

import numpy as np
import warp as wp
from warp.optim import Adam

from hma.world.drive import ROLLERS

_WIDTHS = (28, 64, 64, 6)


@wp.kernel
def _observe(
    q: wp.array2d[float],
    v: wp.array2d[float],
    oil: wp.array2d[wp.float64],
    obs: wp.array2d[float],
):
    i = wp.tid()
    for j in range(12):
        obs[i, j] = float(oil[i, j]) * 1.0e-6
    for j in range(4):
        obs[i, 12 + j] = q[i, 7 + j]
        obs[i, 16 + j] = v[i, 6 + j]
    for side in range(2):
        speed = wp.float32(0.0)
        for j in range(ROLLERS):
            speed += v[i, 10 + ROLLERS * side + j]
        obs[i, 20 + side] = speed / float(ROLLERS)
    rotation = wp.quat(q[i, 4], q[i, 5], q[i, 6], q[i, 3])
    up = wp.quat_rotate_inv(rotation, wp.vec3(0.0, 0.0, 1.0))
    for j in range(3):
        obs[i, 22 + j] = v[i, 3 + j]
        obs[i, 25 + j] = up[j]


@wp.func
def _dot(x: wp.array2d[float], weight: wp.array2d[float], i: int, j: int):
    value = wp.float32(0.0)
    for k in range(x.shape[1]):
        value += x[i, k] * weight[k, j]
    return value


@wp.kernel
def _layer(x: wp.array2d[float], weight: wp.array2d[float], y: wp.array2d[float]):
    i, j = wp.tid()
    y[i, j] = wp.tanh(_dot(x, weight, i, j))


class _Proxy:
    def __init__(self, rows):
        rng = np.random.default_rng(0)
        self.obs = wp.empty((rows, _WIDTHS[0]), dtype=float)
        self.layers = []
        for a, b in zip(_WIDTHS[:-1], _WIDTHS[1:], strict=True):
            w = wp.array(rng.normal(0, a**-0.5, (a, b)), dtype=float, requires_grad=True)
            self.layers.append((w, wp.empty((rows, b), dtype=float, requires_grad=True)))
        self.optimizer = Adam([w.flatten() for w, _ in self.layers])

    def forward(self, rows):
        x = self.obs[rows]
        for weight, output in self.layers:
            y = output[rows]
            wp.launch(_layer, y.shape, inputs=[x, weight], outputs=[y])
            x = y
        return x

    def update(self):
        with wp.Tape() as tape:
            output = self.forward(slice(None))
        tape.backward(grads={output: output})
        self.optimizer.step([w.grad.flatten() for w, _ in self.layers])
        tape.zero()


def measure(batch, commands, *, repeats=1):
    """Warm up once, then time complete schedules including resets of all participating worlds."""
    count, device = batch.count, batch.device
    if not device.is_cuda or batch.dt not in (1 / 256, 1 / 512, 1 / 1024):
        raise ValueError("Expected a 256, 512 or 1024 Hz CUDA batch")
    hz = round(1 / batch.dt)
    stride = hz // 32
    commands = np.ascontiguousarray(commands)
    steps = len(commands)
    if not steps or steps % stride or commands.shape != (steps, count, 6):
        raise ValueError("Expected [steps, worlds, 6] commands in complete 32 Hz intervals")
    if not np.isfinite(commands).all():
        raise ValueError("Expected finite commands")
    if type(repeats) is not int or repeats < 1:
        raise ValueError("Expected a positive schedule count")
    for array, width in ((batch.d.qpos, 11), (batch.d.qvel, 10 + 2 * ROLLERS), (batch.oil, 12)):
        if array.shape[0] != count or array.shape[1] < width:
            raise ValueError("Expected one tracked machine and twelve pressures per world")
    rows = steps // stride * count
    masks = [np.arange(count) % 2 == i for i in range(min(count, 2))]
    free = [device.free_memory]
    runs = []
    with wp.ScopedDevice(device):
        proxy = _Proxy(rows)
        wp.synchronize_device(device)
        for run in range(repeats + 1):
            start = perf_counter()
            for mask in masks:
                batch.reset(mask)
            wp.synchronize_device(device)
            reset = perf_counter()
            for i in range(steps // stride):
                group = slice(i * count, (i + 1) * count)
                wp.launch(
                    _observe,
                    count,
                    inputs=[batch.d.qpos, batch.d.qvel, batch.oil],
                    outputs=[proxy.obs[group]],
                )
                proxy.forward(group)
                batch.run(commands[stride * i : stride * (i + 1)])
            wp.synchronize_device(device)
            collected = perf_counter()
            proxy.update()
            wp.synchronize_device(device)
            end = perf_counter()
            free.append(device.free_memory)
            if run:
                runs.append(
                    {
                        "reset_s": reset - start,
                        "collect_s": collected - reset,
                        "update_s": end - collected,
                    }
                )
    seconds = sum(sum(run.values()) for run in runs)
    decisions = repeats * rows
    return {
        "device": device.name,
        "warp": wp.__version__,
        "worlds": count,
        "steps_per_world_per_schedule": steps,
        "physics_hz": hz,
        "decision_hz": 32,
        "warmup_schedules": 1,
        "runs": runs,
        "seconds": seconds,
        "decisions": decisions,
        "env_steps_per_s": decisions * stride / seconds,
        "decisions_per_s": decisions / seconds,
        "hours_per_million_decisions": seconds * 1e6 / (decisions * 3600),
        "rollout_bytes": rows * (_WIDTHS[0] + _WIDTHS[-1]) * 4,
        "cuda_total_bytes": device.total_memory,
        "cuda_sampled_max_used_bytes": device.total_memory - min(free),
        "cuda_free_bytes_before_and_after_each_schedule": free,
        "reset": "All worlds in even then odd masks at schedule boundaries",
        "observations": "Pre-step pressures (12 ports, MPa), 4 joint angles and rates, "
        "2 mean roller rates, base gyro and up direction from simulator state",
        "proxy": f"FP32 tanh {_WIDTHS}, one forward per decision, one full rollout forward, "
        "backward on half squared output norm and Adam step per schedule",
        "sync": f"Host commands and overflow check every {stride} steps, device sync after resets, "
        "collection and update. Device-wide memory samples outside timing include warmup.",
        "excluded": "Setup, camera, sensor noise, energy accounting, reward, RL and policy control",
    }
