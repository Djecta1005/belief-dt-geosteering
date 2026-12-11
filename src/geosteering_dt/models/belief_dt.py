from __future__ import annotations

import torch
import torch.nn as nn

from .transformer import CausalTransformer


def mlp(sizes, dropout=0.0):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.GELU())
            if dropout:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class BeliefDecisionTransformer(nn.Module):
    def __init__(self, model_cfg, action_cfg, max_ep_len: int = 64):
        super().__init__()
        self.cfg = model_cfg
        self.action_cfg = action_cfg
        self.variant = model_cfg.variant
        H = model_cfg.hidden_size
        self.K = model_cfg.context_length
        self.belief_dim = model_cfg.belief_dim
        self.use_belief = self.variant != "dt"
        self.belief_mode = getattr(model_cfg, "belief_mode", "point")

        self.embed_rtg = nn.Linear(1, H)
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

        if self.use_belief:
            b_out = self.belief_dim * (2 if self.belief_mode == "gaussian" else 1)
            self.belief_head = mlp([H, H, b_out], model_cfg.dropout)

        act_out = action_cfg.action_dim
        if self.variant == "bottleneck":
            self.action_head = mlp([self.belief_dim, H, act_out], model_cfg.dropout)
        elif self.variant == "coupled":
            self.action_head = mlp([H + self.belief_dim, H, act_out], model_cfg.dropout)
        else:
            self.action_head = mlp([H, H, act_out], model_cfg.dropout)

    def forward(self, rtg, states, actions, timesteps, mask=None,
                belief_override=None, belief_correct=None, correct_mask=None, h_override=None):
        B, K = states.shape[0], states.shape[1]
        H = self.cfg.hidden_size
        te = self.embed_timestep(timesteps.clamp(max=self.embed_timestep.num_embeddings - 1))
        r_tok = self.embed_rtg(rtg.unsqueeze(-1)) + te
        s_tok = self.embed_state(states) + te
        if self.action_cfg.mode == "continuous":
            a_tok = self.embed_action(actions) + te
        else:
            a_tok = self.embed_action(actions) + te

        tokens = torch.stack([r_tok, s_tok, a_tok], dim=2).reshape(B, 3 * K, H)
        tokens = self.drop(self.embed_ln(tokens))
        h = self.transformer(tokens)
        h = h.reshape(B, K, 3, H)
        h_state = h[:, :, 1, :]

        out = {}
        b_hat = None
        if self.use_belief:
            raw = self.belief_head(h_state)
            if self.belief_mode == "gaussian":
                b_hat = raw[..., :self.belief_dim]
                out["belief"] = b_hat
                out["belief_logvar"] = raw[..., self.belief_dim:]
            else:
                b_hat = raw
                out["belief"] = b_hat

        b_for_action = belief_override if belief_override is not None else b_hat
        if b_for_action is not None and belief_correct is not None and correct_mask is not None:
            cm = correct_mask.unsqueeze(-1).to(b_for_action.dtype)
            b_for_action = b_for_action * (1.0 - cm) + belief_correct * cm

        if b_for_action is not None:
            out["belief_used"] = b_for_action
        out["h"] = h_state
        h_act = h_state if h_override is None else h_override.expand_as(h_state)
        if self.variant == "bottleneck":
            a = self.action_head(b_for_action)
        elif self.variant == "coupled":
            a = self.action_head(torch.cat([h_act, b_for_action], dim=-1))
        else:
            a = self.action_head(h_act)
        out["action"] = a
        return out
