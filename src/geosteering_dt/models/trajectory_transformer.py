"""Trajectory Transformer (Janner et al. 2021) flavour for the ICCS-2026 study.

Unlike the return-conditioned Decision Transformer, the Trajectory Transformer
treats the trajectory as "one big sequence" and models it autoregressively. We
implement a light, trajectory-level variant suited to geosteering:

  * tokens are interleaved (s_t, a_t) -- no return-to-go conditioning;
  * a multimodal *discrete* action head (625-way) captures the potentially
    multi-modal nature of expert decisions under incomplete information;
  * an auxiliary next-state head turns it into a small world model, matching the
    "world-model"/long-history motivation in the abstract.

This is intended as a contrast baseline to the DT, not a full beam-search
planner; the same causal backbone is reused for a fair comparison.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .transformer import CausalTransformer
from .belief_dt import mlp


class TrajectoryTransformer(nn.Module):
    def __init__(self, model_cfg, action_cfg, max_ep_len: int = 64):
        super().__init__()
        self.cfg = model_cfg
        self.action_cfg = action_cfg
        H = model_cfg.hidden_size
        self.K = model_cfg.context_length

        self.embed_state = nn.Linear(model_cfg.state_dim, H)
        if action_cfg.mode == "continuous":
            self.embed_action = nn.Linear(2, H)
        else:
            self.embed_action = nn.Embedding(action_cfg.n_actions, H)
        self.embed_timestep = nn.Embedding(max_ep_len, H)
        self.embed_ln = nn.LayerNorm(H)
        self.drop = nn.Dropout(model_cfg.dropout)

        self.transformer = CausalTransformer(
            H, model_cfg.n_heads, model_cfg.ff_size, model_cfg.n_layers, model_cfg.dropout
        )
        self.action_head = mlp([H, H, action_cfg.action_dim], model_cfg.dropout)
        self.state_head = mlp([H, H, model_cfg.state_dim], model_cfg.dropout)  # world model

    def forward(self, states, actions, timesteps, mask=None, **_):
        B, K = states.shape[0], states.shape[1]
        H = self.cfg.hidden_size
        te = self.embed_timestep(timesteps.clamp(max=self.embed_timestep.num_embeddings - 1))
        s_tok = self.embed_state(states) + te
        a_tok = self.embed_action(actions) + te
        tokens = torch.stack([s_tok, a_tok], dim=2).reshape(B, 2 * K, H)
        tokens = self.drop(self.embed_ln(tokens))
        h = self.transformer(tokens).reshape(B, K, 2, H)
        h_state = h[:, :, 0, :]
        return {"action": self.action_head(h_state),
                "next_state": self.state_head(h_state)}
