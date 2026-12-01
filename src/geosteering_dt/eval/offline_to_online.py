"""Offline-to-online belief-correction experiment (manuscript Sec. 3.4).

Protocol:
  * Build a *shifted* test set that mimics sensor degradation by doubling the
    gamma-ray noise variance. We do not have the simulator, so we inject Gaussian
    noise into the GR-bearing components of the state at evaluation time. The
    belief target (PF-consensus) is treated as the unobserved ground truth.
  * At a fraction p of randomly selected valid timesteps, replace the predicted
    belief by the ground-truth belief before it reaches the action head; the
    encoder and action head stay frozen (we are in eval / no-grad).
  * Report RCR (and action error) as a function of p.

The Decision-Transformer baseline has no belief variable, so it is evaluated at
p = 0 only.
"""
from __future__ import annotations

import copy
import numpy as np
import torch
from torch.utils.data import Dataset


class ShiftedStateDataset(Dataset):
    """Wraps a sequence dataset and adds Gaussian noise to the GR lead scalars.

    The first two (standardised) state features are the GR-bearing lead scalars;
    'doubling the GR noise variance' is emulated by adding noise of std `gr_sigma`
    to those channels of every drawn window. Deterministic per index via seed.
    """

    def __init__(self, base: Dataset, gr_sigma: float = 1.0, n_gr: int = 2, seed: int = 0):
        self.base = base
        self.gr_sigma = gr_sigma
        self.n_gr = n_gr
        self.seed = seed

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        item = self.base[i]
        item = {k: v.clone() for k, v in item.items()}
        rng = np.random.default_rng(self.seed * 1_000_003 + i)
        noise = rng.normal(0.0, self.gr_sigma, size=(item["states"].shape[0], self.n_gr))
        item["states"][:, : self.n_gr] += torch.from_numpy(noise.astype(np.float32))
        return item


def make_correction_fn(p: float, seed: int = 0):
    """Returns a belief_override_fn for Trainer.evaluate that corrects rate p."""
    counter = {"n": 0}

    def fn(batch):
        if p <= 0.0:
            return {}
        mask = batch["mask"]
        B, K = mask.shape
        rng = np.random.default_rng(seed * 7919 + counter["n"])
        counter["n"] += 1
        draw = rng.random((B, K)) < p
        cm = torch.from_numpy(draw.astype(np.float32)).to(mask.device) * mask
        return {"belief_correct": batch["belief"], "correct_mask": cm}

    return fn


def run_correction_curve(trainer, shifted_ds, p_values=(0.0, 0.05, 0.10, 0.20),
                         seed: int = 0):
    from torch.utils.data import DataLoader

    loader = DataLoader(shifted_ds, batch_size=trainer.cfg.train.batch_size, shuffle=False)
    rows = []
    has_belief = trainer.model.__class__.__name__ == "BeliefDecisionTransformer" \
        and trainer.model.use_belief
    for p in p_values:
        if p > 0.0 and not has_belief:
            continue
        fn = make_correction_fn(p, seed=seed) if has_belief else None
        res = trainer.evaluate(loader=loader, belief_override_fn=fn)
        rows.append({"p": p, **res})
        print(f"  correction p={p:.2f}: "
              + " ".join(f"{k}={v:.4f}" for k, v in res.items()))
    return rows
