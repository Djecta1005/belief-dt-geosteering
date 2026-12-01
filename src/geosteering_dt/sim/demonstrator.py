"""The DRL+PF demonstrator: the ICCS double-DQN (`rogii_try_new_37_best5_penalty_deg_mid_project1.pth`) acting on
the filter's 266-d state.

Its 289 actions are a 17 x 17 grid of target-line control points: act1, act2 in -4 .. 4 ft, 0.5 ft apart
(`avail_actions` of `geosteering_v2.py`, act1 the outer loop).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .env import ASSETS

STEPS = np.arange(-4, 4.5, 0.5)
ACTIONS = np.array([(x, y) for x in STEPS for y in STEPS], dtype=np.float32)   # (289, 2): act1, act2 (ft)
ACTION_LIMIT = 4.0


class DeepQNetwork(nn.Module):
    """rl/network.py: 266 -> 532 -> 1064 -> 532 -> 289, ReLU."""

    def __init__(self, n_states: int = 266, n_actions: int = len(ACTIONS)):
        super().__init__()
        self.fc1 = nn.Linear(n_states, n_states * 2)
        self.fc2 = nn.Linear(n_states * 2, n_states * 4)
        self.fc3 = nn.Linear(n_states * 4, n_states * 2)
        self.fc4 = nn.Linear(n_states * 2, n_actions)

    def forward(self, x):
        return self.fc4(F.relu(self.fc3(F.relu(self.fc2(F.relu(self.fc1(x)))))))


class Demonstrator:
    """Greedy (or epsilon-greedy) action of the trained Q-network."""

    def __init__(self, weights: Path = ASSETS / "dqn_best5.pth"):
        self.q = DeepQNetwork()
        self.q.load_state_dict(torch.load(weights, map_location="cpu"))
        self.q.eval()

    @torch.no_grad()
    def greedy(self, state: np.ndarray) -> int:
        return int(self.q(torch.as_tensor(state)[None]).argmax())

    def act(self, state: np.ndarray, epsilon: float = 0.0, rng: np.random.Generator | None = None) -> tuple[int, int]:
        """(action taken, greedy action); with probability epsilon a uniformly random grid action is taken."""
        g = self.greedy(state)
        if epsilon > 0 and rng is not None and rng.uniform() < epsilon:
            return int(rng.integers(len(ACTIONS))), g
        return g, g
