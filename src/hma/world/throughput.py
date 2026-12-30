"""Time a CUDA batch as a 32 Hz controller would drive it, from supplied commands."""

from time import perf_counter

import numpy as np
import warp as wp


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
    masks = [np.arange(count) % 2 == i for i in range(min(count, 2))]
    free = [device.free_memory]
    runs = []
    with wp.ScopedDevice(device):
        wp.synchronize_device(device)
        for run in range(repeats + 1):
            start = perf_counter()
            for mask in masks:
                batch.reset(mask)
            wp.synchronize_device(device)
            reset = perf_counter()
            for i in range(0, steps, stride):
                batch.run(commands[i : i + stride])
            wp.synchronize_device(device)
            end = perf_counter()
            free.append(device.free_memory)
            if run:
                runs.append({"reset_s": reset - start, "collect_s": end - reset})
    seconds = sum(sum(run.values()) for run in runs)
    decisions = repeats * steps // stride * count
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
        "cuda_total_bytes": device.total_memory,
        "cuda_sampled_max_used_bytes": device.total_memory - min(free),
        "cuda_free_bytes_before_and_after_each_schedule": free,
        "reset": "All worlds in even then odd masks at schedule boundaries",
        "sync": f"Host commands and overflow check every {stride} steps, device sync after resets "
        "and at the end. Device-wide memory samples outside timing include warmup.",
        "excluded": "Setup, sensors, camera, energy accounting, reward and any policy",
    }
