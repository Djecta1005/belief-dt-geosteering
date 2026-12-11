from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from geosteering_dt.config import DATA_DIR, EXPERT_DIR, PROCESSED_DIR, ActionConfig, ModelConfig
from geosteering_dt.eval.closed_loop import Normaliser
from geosteering_dt.models.belief_dt import BeliefDecisionTransformer
from geosteering_dt.sim import Assets, Demonstrator
from geosteering_dt.sim.demonstrator import DeepQNetwork

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("dt", "parallel", "coupled", "bottleneck")
BELIEF_VARIANTS = ("parallel", "coupled", "bottleneck")
REAL_NPZ = PROCESSED_DIR / "sim.npz"
needs_real_data = pytest.mark.skipif(not REAL_NPZ.is_file(), reason=f"the real dataset is not at {REAL_NPZ}")
EXPERT_SUBDIR = EXPERT_DIR.relative_to(DATA_DIR)
DDRL_SUBPATH = Path("ddrl-data") / "decision_transformer_dataset_cleaned.pkl"


def write_synthetic_assets(folder: Path, seed: int = 0) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    md = np.arange(0.0, 3401.0, 0.5)
    gr = 100 + 15 * np.sin(md / 3.1) + 8 * np.sin(md / 1.3)
    sand = (md > 3212) & (md < 3227)
    gr[sand] = 40 + 5 * np.sin(md[sand] / 0.9)
    pd.DataFrame({"md": md, "GR": gr}).to_csv(folder / "gr1.csv", index=False)
    rng = np.random.default_rng(seed)
    (folder / "distribution.json").write_text(json.dumps({
        "dataset": rng.normal(0, 0.5, 2000).tolist(), "bw_method_factor": 0.05, "total_zeros": 98,
        "total_samples": 100}))
    torch.manual_seed(seed)
    torch.save(DeepQNetwork().state_dict(), folder / "dqn_best5.pth")
    return folder


def run_script(args: list[str], data: Path, artifacts: Path, timeout: int = 900) -> subprocess.CompletedProcess:
    env = os.environ | {"GEOSTEERING_DT_DATA": str(data), "GEOSTEERING_DT_ARTIFACTS": str(artifacts),
                        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "WANDB_MODE": "disabled"}
    return subprocess.run([sys.executable, *args], cwd=ROOT, env=env, capture_output=True, text=True,
                          timeout=timeout)


def check_run(res: subprocess.CompletedProcess) -> str:
    assert res.returncode == 0, f"{' '.join(res.args)} failed:\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}"
    return res.stdout


def write_synthetic_dataset(npz: Path, assets_dir: Path, wells: int = 30, noise: float = 0.01) -> Path:
    from geosteering_dt.sim import ACTIONS, GeosteeringSim, SimConfig
    sim = GeosteeringSim(SimConfig(gr_noise_rel=noise, particles=200), Assets(assets_dir))
    demo = Demonstrator(assets_dir / "dqn_best5.pth")
    rows = {k: [] for k in ("states", "actions", "greedy_actions", "actions_ct", "rewards", "rtg", "belief", "dip",
                            "pf_mean", "pf_map", "pf_std", "in_res")}
    eps_of = {"ep_seed": [], "ep_eps": [], "ep_rcr": [], "ep_reward": []}
    for seed in range(wells):
        eps, rng = (0.0, 0.2)[seed % 2], np.random.default_rng(seed + 1_000_003)
        sim.reset(seed)
        rewards = []
        while not sim.done:
            truth, pf = sim.truth_belief(), sim.pf_belief()
            a, greedy = demo.act(sim.demonstrator_state(), eps, rng)
            for k, v in (("states", sim.observation()), ("belief", truth), ("dip", sim.true_dip_deg()),
                         ("in_res", bool((truth >= 0).all())), ("pf_mean", pf["mean"]), ("pf_map", pf["map"]),
                         ("pf_std", pf["std"]), ("actions", a), ("greedy_actions", greedy), ("actions_ct", ACTIONS[a])):
                rows[k].append(v)
            rewards.append(sim.step(*ACTIONS[a]))
        rows["rewards"] += rewards
        rows["rtg"] += np.cumsum(rewards[::-1])[::-1].tolist()
        for k, v in (("ep_seed", seed), ("ep_eps", eps), ("ep_rcr", sim.rcr()), ("ep_reward", sum(rewards))):
            eps_of[k].append(v)
    arr = {k: np.asarray(v) for k, v in rows.items()} | {k: np.asarray(v) for k, v in eps_of.items()}
    for k in ("states", "actions_ct", "belief", "ep_eps", "ep_rcr", "ep_reward"):
        arr[k] = arr[k].astype(np.float32)
    lens = np.full(wells, sim.cfg.decisions, np.int64)
    arr |= {"ep_start": np.concatenate([[0], np.cumsum(lens)[:-1]]), "ep_len": lens,
            "ep_id": np.repeat(np.arange(wells), lens), "gr_noise_rel": np.float32(noise)}
    npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz, **arr)
    return npz


def write_synthetic_ddrl(pkl: Path, episodes: int = 40, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(episodes):
        pos = rng.uniform(0.2, 0.8)
        rewards = rng.normal(-5.0, 2.0, 29)
        rtg = np.cumsum(rewards[::-1])[::-1]
        for t in range(29):
            pos = float(np.clip(pos + rng.normal(0, 0.1), -0.3, 1.3))
            state = [float(rng.normal(0, 0.05))]
            for _ in range(5):
                state.append(float(rng.uniform()))
                p0 = pos + rng.normal(0, 0.05, 26)
                state.extend(np.stack([p0, 1 - p0], axis=1).ravel().tolist())
            rows.append({"episode_id": 100 + e, "step_t": t, "state_t": state, "action_t": int(rng.integers(0, 625)),
                         "return_to_go_t": float(rtg[t]), "reward_t": float(rewards[t])})
    pkl.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_pickle(pkl)
    return pkl


def write_synthetic_experts(expert_dir: Path, players: int = 12, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    horizons = np.array([3722.0, 3727.0, 3645.0, 3770.0, 3705.0, 3574.0])
    md = np.linspace(0.0, 6600.0, 120)
    for rnd in ("round1", "round2"):
        folder = expert_dir / rnd / "json"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "answer.json").write_text("{}")
        for i in range(players):
            target = 3713.5 + rng.normal(0, 4)
            tvd = np.where(md <= 2900, md, 2900 + (target - 2900) * (1 - np.exp(-(md - 2900) / 500)))
            vs = np.maximum(md - 2900, 0.0)
            incl = np.concatenate([[0.0], np.arctan2(np.diff(vs), np.diff(tvd))])
            points = [{"md": float(m), "incl": float(a), "azim": 0.0, "tvd": float(z), "vs": float(v)}
                      for m, a, z, v in zip(md, incl, tvd, vs)]
            snaps = []
            for j, bit in enumerate(np.linspace(3300, 6400, 8)):
                mdp = np.linspace(2900, bit, 4).tolist()
                snaps.append({"timestamp": f"2021-09-15 16:{10 + j:02d}:00", "md_points": mdp,
                              "tvd_shifts": rng.normal(0, 3, 4).tolist(),
                              "horizon_depths": (horizons + rng.normal(0, 1, 6)).tolist()})
            rng.shuffle(snaps)
            (folder / f"Player #{i:03d}.json").write_text(json.dumps(
                {"player_id": i, "round_id": rnd, "measurement_unit": "m",
                 "final_trajectory": {"well_points": points}, "interpretation_time_lapse": snaps}))
    return expert_dir


def write_kde_dynamics(npz: Path, seed: int = 0) -> Path:
    npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(npz, delta=np.random.default_rng(seed).normal(0, 0.02, 500).astype(np.float32), zero_frac=0.98)
    return npz


@pytest.fixture(scope="session")
def offline_world(tmp_path_factory) -> SimpleNamespace:
    root = tmp_path_factory.mktemp("offline")
    data, artifacts = root / "data", root / "artifacts"
    write_synthetic_ddrl(data / DDRL_SUBPATH)
    write_synthetic_experts(data / EXPERT_SUBDIR)
    write_kde_dynamics(artifacts / "processed" / "kde_dynamics.npz")
    return SimpleNamespace(root=root, data=data, artifacts=artifacts, processed=artifacts / "processed")


@pytest.fixture(scope="session")
def world(tmp_path_factory) -> SimpleNamespace:
    root = tmp_path_factory.mktemp("world")
    data, artifacts = root / "data", root / "artifacts"
    assets_dir = write_synthetic_assets(data / "simulator")
    npz = write_synthetic_dataset(artifacts / "processed" / "sim.npz", assets_dir)
    return SimpleNamespace(root=root, data=data, artifacts=artifacts, assets_dir=assets_dir, npz=npz)


@pytest.fixture(scope="session")
def assets(world) -> Assets:
    return Assets(world.assets_dir)


@pytest.fixture(scope="session")
def demonstrator(world) -> Demonstrator:
    return Demonstrator(world.assets_dir / "dqn_best5.pth")


def make_model(variant: str, K: int = 6, seed: int = 0, state_dim: int = 28) -> BeliefDecisionTransformer:
    torch.manual_seed(seed)
    cfg = ModelConfig(context_length=K, hidden_size=32, ff_size=64, n_heads=2, n_layers=2, dropout=0.1,
                      state_dim=state_dim, variant=variant)
    return BeliefDecisionTransformer(cfg, ActionConfig(mode="continuous"), max_ep_len=32)


def random_batch(B: int = 4, K: int = 6, seed: int = 0, state_dim: int = 28) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {"rtg": torch.randn(B, K, generator=g), "states": torch.randn(B, K, state_dim, generator=g),
            "act_target_ct": torch.randn(B, K, 2, generator=g), "belief": torch.randn(B, K, 2, generator=g),
            "timesteps": torch.arange(K).repeat(B, 1), "mask": torch.ones(B, K),
            "act_target": torch.zeros(B, K, dtype=torch.long)}


def identity_normaliser(state_dim: int = 28, rtg_scale: float = 1.0) -> Normaliser:
    return Normaliser(np.zeros(state_dim, np.float32), np.ones(state_dim, np.float32), rtg_scale,
                      np.zeros(2, np.float32), np.ones(2, np.float32))
