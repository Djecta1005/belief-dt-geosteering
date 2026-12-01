"""The simulator port against the original ICCS code (`solo-API-1-target_line`, from the zip).

Set ICCS_SIM_SRC to the unzipped `solo-API-1-target_line` directory to run the comparisons; without it only the
self-contained checks run.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from geosteering_dt.sim import ACTIONS, Assets, Demonstrator, GeosteeringSim, SimConfig
from geosteering_dt.sim.env import ASSETS, _true_boundary

SRC = os.environ.get("ICCS_SIM_SRC")
needs_assets = pytest.mark.skipif(not (ASSETS / "gr1.csv").exists(), reason="data/iccs-sim assets missing")
needs_original = pytest.mark.skipif(not SRC, reason="ICCS_SIM_SRC not set")


@pytest.fixture(scope="module")
def original(tmp_path_factory):
    """The original Geosteering class (cwd-relative file reads), the random geology instead of round 1."""
    cwd = os.getcwd()
    os.chdir(SRC)
    sys.path.insert(0, SRC)
    import geosteering_v2 as g
    g.Geosteering.TrueBoundary1 = lambda self: -self.boundary.copy()
    env = g.Geosteering(pf=True, best=5)
    env.nParticles = 200                       # trajectory, reward and gamma ray do not depend on the filter
    env.nSteps = 1450
    env.nDecisions = env.nSteps // env.DecisionFreq
    env.nDiscretizations = env.nSteps + env.DecisionFreq
    yield env
    os.chdir(cwd)


@needs_assets
@needs_original
@pytest.mark.parametrize("seed", [0, 1, 7, 123])
def test_geology_is_identical(original, seed):
    np.random.seed(seed)
    original.boundary = np.zeros(original.nDiscretizations + 1)
    original.TrueBoundaryFunc()
    ours = _true_boundary(np.random.RandomState(seed), original.kde, original.zero_frac, original.nDiscretizations)
    np.testing.assert_array_equal(ours, original.boundary)


@needs_assets
@needs_original
def test_trajectory_reward_and_gamma_are_identical(original):
    np.random.seed(3)
    original.reset()
    sim = GeosteeringSim(SimConfig(particles=200))
    sim.reset(0)
    sim.boundary = original.boundary.copy()          # same geology, whatever the kde draw
    sim._measure(np.arange(0, sim.bd + 1))
    rng = np.random.default_rng(0)
    for _ in range(sim.cfg.decisions):
        a = int(rng.integers(len(ACTIONS)))
        _, r_orig, done, _ = original.pf_step(a)
        r_ours = sim.step(*ACTIONS[a])
        assert r_ours == pytest.approx(r_orig, abs=1e-9)
    assert done and sim.done
    np.testing.assert_allclose(sim.bitdepth, original.bitdepth, atol=1e-9)
    np.testing.assert_allclose(sim.gamma[1:], original.gamma[1:], atol=1e-9)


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
