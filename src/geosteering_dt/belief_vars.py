from __future__ import annotations

import numpy as np

NAMES = {"topbase": ("top", "base"), "basedip": ("base", "dip")}


def dataset_target(arr: dict, kind: str, source: str = "truth") -> np.ndarray:
    if kind == "topbase":
        return (arr["pf_mean"] if source == "pf" else arr["belief"]).astype(np.float32)
    if kind == "basedip":
        if source == "pf":
            raise ValueError("the dataset records no filter dip; basedip trains on the truth")
        return np.stack([arr["belief"][:, 1], arr["dip"]], axis=1).astype(np.float32)
    raise ValueError(kind)


def truth(sim, kind: str) -> np.ndarray:
    b = sim.truth_belief()
    return b if kind == "topbase" else np.array([b[1], sim.true_dip_deg()])


def from_filter(sim, kind: str) -> np.ndarray:
    pf = sim.pf_belief()
    return pf["mean"] if kind == "topbase" else np.array([pf["mean"][1], pf["dip"]])
