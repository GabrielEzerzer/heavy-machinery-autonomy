"""Keep a second of samples from drowning out a single goal."""

import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from hma.extraction.control import FPS, ROW, SIZE


class Balanced(BaseFeaturesExtractor):
    def __init__(self, observation_space):
        super().__init__(observation_space, int(SIZE))
        self.register_buffer("scales", torch.tensor([1.0, 6.0, 6.0, 1.0, 1.0, 0.25, 0.05, 0.05]))

    def forward(self, obs):
        split = 11 + ROW * FPS
        history = obs[:, 11:split].reshape(-1, FPS, ROW).clone()
        now = history[:, :1, -3:-2].clone()
        history[:, :, -4:-2] -= now * (history[:, :, -3:-2] > 0)
        history = history.flatten(1)
        return torch.cat(
            (
                3 * obs[:, :3].clamp(-2, 2),
                obs[:, 3:11] / self.scales,
                0.5 * history / history.norm(dim=1, keepdim=True).clamp(min=1),
                obs[:, split:].clamp(-2, 2) / 16,
            ),
            dim=1,
        )
