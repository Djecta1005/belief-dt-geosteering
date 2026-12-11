from __future__ import annotations

from pathlib import Path
import numpy as np

from .sequence_dataset import (
    GeosteeringSequenceDataset, NormStats, episode_split, fit_norm_stats,
)


def load_arrays(npz_path: Path) -> dict:
    if not Path(npz_path).is_file():
        raise FileNotFoundError(f"no processed dataset at {npz_path}: build it first with "
                                f"`python scripts/offline/01_prepare_data.py --dataset ddrl` (or `--dataset expert`)")
    d = np.load(npz_path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def filter_by_quality(arr, ep_ids, key="ep_rcr", min_quality=None, top_frac=None):
    if key not in arr or (min_quality is None and top_frac is None):
        return ep_ids
    q = arr[key][ep_ids].astype(float)
    if key == "ep_offdist":
        q = -q
    keep = np.ones(len(ep_ids), bool)
    if min_quality is not None:
        thr = -min_quality if key == "ep_offdist" else min_quality
        keep &= q >= thr
    if top_frac is not None:
        cut = np.quantile(q, 1.0 - top_frac)
        keep &= q >= cut
    return ep_ids[keep]


def make_datasets(npz_path: Path, cfg, seed: int = 0,
                  quality_key: str = "ep_rcr", min_quality=None, top_frac=None,
                  quality_splits=("train",)):
    arr = load_arrays(npz_path)
    n_ep = len(arr["ep_start"])
    train_ep, val_ep, test_ep = episode_split(
        n_ep, cfg.train.val_split, cfg.train.test_split, seed=seed)

    splits = {"train": train_ep, "val": val_ep, "test": test_ep}
    for name in quality_splits:
        splits[name] = filter_by_quality(arr, splits[name], quality_key,
                                         min_quality, top_frac)
    train_ep, val_ep, test_ep = splits["train"], splits["val"], splits["test"]

    train_rows = []
    for e in train_ep:
        s0, L = int(arr["ep_start"][e]), int(arr["ep_len"][e])
        train_rows.extend(range(s0, s0 + L))
    stats = fit_norm_stats(arr, np.asarray(train_rows, np.int64))

    K = cfg.model.context_length
    mk = lambda ids: GeosteeringSequenceDataset(arr, ids, stats, K, cfg.action)
    return {
        "arr": arr,
        "stats": stats,
        "train": mk(train_ep),
        "val": mk(val_ep),
        "test": mk(test_ep),
        "splits": {"train": train_ep, "val": val_ep, "test": test_ep},
    }
