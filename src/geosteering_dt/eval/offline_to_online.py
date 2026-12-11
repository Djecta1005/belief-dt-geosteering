from __future__ import annotations

import copy
import numpy as np
import torch
from torch.utils.data import Dataset


class ShiftedStateDataset(Dataset):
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
