from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .env import ASSETS

STEPS = np.arange(-4, 4.5, 0.5)
ACTIONS = np.array([(x, y) for x in STEPS for y in STEPS], dtype=np.float32)
ACTION_LIMIT = 4.0


class DeepQNetwork(nn.Module):
    def __init__(self, n_states: int = 266, n_actions: int = len(ACTIONS)):
        super().__init__()
        self.fc1 = nn.Linear(n_states, n_states * 2)
        self.fc2 = nn.Linear(n_states * 2, n_states * 4)
        self.fc3 = nn.Linear(n_states * 4, n_states * 2)
        self.fc4 = nn.Linear(n_states * 2, n_actions)

    def forward(self, x):
        return self.fc4(F.relu(self.fc3(F.relu(self.fc2(F.relu(self.fc1(x)))))))


class Demonstrator:
    def __init__(self, weights: Path = ASSETS / "dqn_best5.pth"):
        if not Path(weights).is_file():
            raise FileNotFoundError(f"demonstrator weights not found at {weights}: download the data with "
                                    f"`python scripts/download_data.py` (see data/README.md)")
        self.q = DeepQNetwork()
        self.q.load_state_dict(torch.load(weights, map_location="cpu"))
        self.q.eval()

    @torch.no_grad()
    def greedy(self, state: np.ndarray) -> int:
        return int(self.q(torch.as_tensor(state)[None]).argmax())

    def act(self, state: np.ndarray, epsilon: float = 0.0, rng: np.random.Generator | None = None) -> tuple[int, int]:
        g = self.greedy(state)
        if epsilon > 0 and rng is not None and rng.uniform() < epsilon:
            return int(rng.integers(len(ACTIONS))), g
        return g, g
