from pathlib import Path

import numpy as np
import pytest

import torch

from conftest import identity_normaliser
from geosteering_dt.eval.closed_loop import DECISIONS, demonstrator_rollout, full_containment, rollout
from geosteering_dt.sim import ACTIONS, Assets, Demonstrator, GeosteeringSim, SimConfig
from geosteering_dt.sim.env import ASSETS, _true_boundary

REFERENCE = Path(__file__).resolve().parent / "data" / "original_sim.npz"
needs_assets = pytest.mark.skipif(not (ASSETS / "gr1.csv").exists(), reason="data/simulator assets missing")


@pytest.fixture(scope="module")
def original():
    with np.load(REFERENCE) as d:
        return {k: d[k] for k in d.files}


@pytest.mark.parametrize("seed", [0, 1, 7, 123])
def test_geology_is_identical(original, seed):
    ours = _true_boundary(np.random.RandomState(seed), original["kde"], float(original["zero_frac"]), int(original["n_disc"]))
    np.testing.assert_allclose(ours, original[f"boundary_{seed}"], rtol=0, atol=1e-12)


@needs_assets
def test_trajectory_reward_and_gamma_are_identical(original):
    sim = GeosteeringSim(SimConfig(particles=200))
    sim.reset(0)
    sim.boundary = original["episode_boundary"].copy()
    sim._measure(np.arange(0, sim.bd + 1))
    assert len(original["actions"]) == sim.cfg.decisions
    for a, r_orig in zip(original["actions"], original["rewards"]):
        r_ours = sim.step(*ACTIONS[int(a)])
        assert r_ours == pytest.approx(float(r_orig), abs=1e-9)
    assert sim.done
    np.testing.assert_allclose(sim.bitdepth, original["bitdepth"], atol=1e-9)
    np.testing.assert_allclose(sim.gamma[1:], original["gamma"][1:], atol=1e-9)


@needs_assets
def test_episode_shapes_and_truth():
    sim = GeosteeringSim(SimConfig(particles=500))
    sim.reset(5)
    demo = Demonstrator()
    assert sim.demonstrator_state().shape == (266,)
    assert sim.observation().shape == (28,)
    for _ in range(sim.cfg.decisions):
        sim.step(*ACTIONS[demo.greedy(sim.demonstrator_state())])
        d_top, d_base = sim.truth_belief()
        assert d_top + d_base == pytest.approx(sim.cfg.thickness_ft)
        assert np.isfinite(sim.pf_belief()["mean"]).all()
    assert sim.done and sim.t == 29 and len(sim.in_layer()) == 1450
    assert 0.0 <= sim.rcr() <= 1.0


@needs_assets
def test_noise_changes_only_the_measurement():
    a, b = GeosteeringSim(SimConfig(pf=False)), GeosteeringSim(SimConfig(pf=False, gr_noise_rel=0.01))
    a.reset(11)
    b.reset(11)
    np.testing.assert_array_equal(a.boundary, b.boundary)
    assert not np.allclose(a.gamma[:51], b.gamma[:51])


FLAT = np.zeros(1501)
FAULT = np.where(np.arange(1501) >= 700, 20.0, 0.0)


class Straight(torch.nn.Module):
    K, use_belief = 5, False

    def forward(self, rtg, states, actions, timesteps, mask=None, **kw):
        return {"action": torch.zeros(*states.shape[:2], 2)}


def test_an_episode_ends_after_29_decisions(assets):
    sim = GeosteeringSim(SimConfig(pf=False), assets)
    sim.reset(4)
    rng = np.random.default_rng(0)
    for t in range(DECISIONS):
        assert not sim.done and sim.t == t
        sim.step(*rng.uniform(-4, 4, 2))
    assert sim.done and sim.t == DECISIONS and sim.bd == sim.cfg.n_disc
    assert len(sim.in_layer()) == 1450
    with pytest.raises(RuntimeError, match="reset"):
        sim.step(0.0, 0.0)
    sim.reset(5)
    assert not sim.done and sim.t == 0


@pytest.mark.parametrize("thickness", [15.0, 10.0])
def test_distances_to_top_and_base_add_up_to_the_thickness(assets, thickness):
    sim = GeosteeringSim(SimConfig(particles=200, thickness_ft=thickness), assets)
    sim.reset(6)
    rng = np.random.default_rng(1)
    while not sim.done:
        d_top, d_base = sim.truth_belief()
        assert d_top + d_base == pytest.approx(thickness)
        assert sim.pf_belief()["mean"].sum() == pytest.approx(thickness)
        inside = sim.boundary[sim.bd] - thickness < sim.bitdepth[sim.bd] < sim.boundary[sim.bd]
        assert inside == (d_top > 0 and d_base > 0)
        sim.step(*rng.uniform(-4, 4, 2))


def test_a_straight_well_through_a_flat_layer(assets):
    (w,) = rollout(Straight(), identity_normaliser(), [1], SimConfig(pf=False), -100.0, assets=assets,
                   setups=[{"boundary": FLAT}], keep=True)
    np.testing.assert_allclose(w["bitdepth"], -7.5, atol=1e-5)
    assert w["rcr"] == 1.0 and w["violations"] == 0 and full_containment([w["rcr"]]) == 1.0
    assert w["centre_ft"] == pytest.approx(0.0, abs=1e-5)
    assert w["return"] == pytest.approx(0.0, abs=1e-3)


def test_a_straight_well_above_the_centre(assets):
    sim = GeosteeringSim(SimConfig(pf=False), assets)
    sim.reset(1, boundary=FLAT, start=np.full(51, -10.0))
    rewards = [sim.step(0.0, 0.0) for _ in range(DECISIONS)]
    np.testing.assert_allclose(rewards, -50 / 6, atol=1e-5)
    assert sim.rcr() == 1.0 and sim.centre_distance() == pytest.approx(2.5, abs=1e-5)


def test_a_straight_well_across_a_fault(assets):
    wells = rollout(Straight(), identity_normaliser(), [1, 2], SimConfig(pf=False), -100.0, assets=assets,
                    setups=[{"boundary": FLAT}, {"boundary": FAULT}])
    w = wells[1]
    assert w["rcr"] == pytest.approx(649 / 1450)
    assert w["violations"] == 17
    assert w["centre_ft"] == pytest.approx(20 * 801 / 1450, abs=1e-4)
    assert w["return"] == pytest.approx(-17 / 6 * 801, abs=1e-3)
    assert full_containment([x["rcr"] for x in wells]) == 0.5


def test_rcr_counts_feet_strictly_inside(assets):
    sim = GeosteeringSim(SimConfig(pf=False), assets)
    sim.reset(1, boundary=FLAT)
    sim.bd = sim.cfg.n_disc
    sim.bitdepth[:] = -7.5
    assert sim.rcr() == 1.0
    sim.bitdepth[1000] = 0.0
    assert sim.rcr() == pytest.approx(1449 / 1450)
    assert full_containment([sim.rcr()]) == 0.0
    sim.bitdepth[51:] = -15.0
    assert sim.rcr() == 0.0
    sim.bitdepth[51:776] = -7.5
    assert sim.rcr() == 0.5


def test_full_containment_is_the_share_of_wells_with_rcr_one():
    assert full_containment([1.0, 1.0, 0.999, 0.5]) == 0.5
    assert full_containment([1 - 1e-12]) == 1.0


def test_the_demonstrator_drills_whole_wells(assets, demonstrator):
    rows = demonstrator_rollout([1, 2], SimConfig(particles=200), assets=assets, demo=demonstrator)
    for r in rows:
        assert 0.0 <= r["rcr"] <= 1.0 and 0 <= r["violations"] <= DECISIONS and np.isfinite(r["return"])
