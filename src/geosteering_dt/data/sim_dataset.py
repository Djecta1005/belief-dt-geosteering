"""Offline dataset from the DRL+PF demonstrator drilling the ICCS simulator (closed loop, truth recorded).

Each episode is one random-geology well, seed = episode seed (the geology is a function of the seed alone). At
every one of the 29 decisions the row holds what the sequence model may see and what it is trained against:

    states       (28)  the observation: gamma ray over the last 50 ft every 2 ft, inclination, bit TVD (sim.observation)
    actions      ()    the demonstrator's grid action taken (0..288); greedy_actions: its greedy choice
    actions_ct   (2)   that action as target-line control points (act1, act2), ft
    rewards, rtg       the simulator's reward and the return to go from this decision
    belief       (2)   the TRUE [d_top, d_base] at the bit (ft) -- the belief head's target
    dip          ()    the true base dip at the bit (deg)
    pf_mean, pf_map (2), pf_std ()   the demonstrator's filter at the bit (for PF correction and reference)
    in_res       ()    the bit inside the layer at this decision (truth)

The behaviour policy is epsilon-greedy with epsilon cycling over `epsilons` by seed, so returns span a range for
return conditioning and the data contain recoveries from off-centre states.
"""
from __future__ import annotations

import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np

STEP_KEYS = ("states", "actions", "greedy_actions", "actions_ct", "rewards", "belief", "dip",
             "pf_mean", "pf_map", "pf_std", "in_res")


def run_episode(sim, demo, seed: int, epsilon: float) -> dict:
    """One well drilled by the demonstrator; per-decision arrays plus the well's RCR and return."""
    from ..sim import ACTIONS
    rng = np.random.default_rng(seed + 1_000_003)
    sim.reset(seed)
    rows = {k: [] for k in STEP_KEYS}
    while not sim.done:
        truth = sim.truth_belief()
        pf = sim.pf_belief()
        a, g = demo.act(sim.demonstrator_state(), epsilon, rng)
        rows["states"].append(sim.observation())
        rows["belief"].append(truth)
        rows["dip"].append(sim.true_dip_deg())
        rows["in_res"].append(bool((truth >= 0).all()))
        rows["pf_mean"].append(pf["mean"])
        rows["pf_map"].append(pf["map"])
        rows["pf_std"].append(pf["std"])
        rows["actions"].append(a)
        rows["greedy_actions"].append(g)
        rows["actions_ct"].append(ACTIONS[a])
        rows["rewards"].append(sim.step(*ACTIONS[a]))
    out = {k: np.asarray(v) for k, v in rows.items()}
    out["rtg"] = np.cumsum(out["rewards"][::-1])[::-1].copy()
    out["rcr"] = sim.rcr()
    return out


def _worker(job):
    seeds, epsilons, noise, particles = job
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch
    torch.set_num_threads(1)
    from ..sim import Demonstrator, GeosteeringSim, SimConfig
    sim = GeosteeringSim(SimConfig(gr_noise_rel=noise, particles=particles))
    demo = Demonstrator()
    return [(s, epsilons[s % len(epsilons)], run_episode(sim, demo, s, epsilons[s % len(epsilons)])) for s in seeds]


def build(out: Path, episodes: int, first_seed: int = 0, epsilons=(0.0, 0.1, 0.2), noise: float = 0.01,
          particles: int = 10000, workers: int = 24, chunk: int = 25) -> Path:
    seeds = np.arange(first_seed, first_seed + episodes)
    jobs = [(seeds[i:i + chunk].tolist(), tuple(epsilons), noise, particles) for i in range(0, len(seeds), chunk)]
    eps_out = []
    with Pool(workers) as pool:
        for k, res in enumerate(pool.imap(_worker, jobs), 1):
            eps_out += res
            if k % max(1, len(jobs) // 20) == 0 or k == len(jobs):
                print(f"  {len(eps_out)}/{episodes} episodes", flush=True)
    eps_out.sort(key=lambda r: r[0])
    lens = np.array([len(r[2]["rewards"]) for r in eps_out])
    arr = {k: np.concatenate([r[2][k] for r in eps_out]) for k in (*STEP_KEYS, "rtg")}
    arr["states"] = arr["states"].astype(np.float32)
    arr["actions_ct"] = arr["actions_ct"].astype(np.float32)
    arr["belief"] = arr["belief"].astype(np.float32)
    arr["ep_start"] = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64)
    arr["ep_len"] = lens.astype(np.int64)
    arr["ep_id"] = np.repeat(np.arange(len(lens)), lens)
    arr["ep_seed"] = np.array([r[0] for r in eps_out], np.int64)
    arr["ep_eps"] = np.array([r[1] for r in eps_out], np.float32)
    arr["ep_rcr"] = np.array([r[2]["rcr"] for r in eps_out], np.float32)
    arr["ep_reward"] = np.array([r[2]["rewards"].sum() for r in eps_out], np.float32)
    arr["gr_noise_rel"] = np.float32(noise)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arr)
    return out
