import numpy as np
import pytest
import torch

from conftest import BELIEF_VARIANTS, VARIANTS, identity_normaliser, make_model, random_batch
from geosteering_dt.eval.closed_loop import DECISIONS, rollout
from geosteering_dt.sim import SimConfig
from geosteering_dt.training.sim_windows import forward

B, K, J = 3, 6, 4


def corrected(model, b, positions):
    cm = torch.zeros(B, K)
    cm[:, positions] = 1
    bc = torch.full((B, K, 2), 7.0)
    with torch.no_grad():
        return forward(model, b), forward(model, b, belief_correct=bc, correct_mask=cm), bc, cm


@pytest.mark.parametrize("variant", VARIANTS)
def test_an_empty_correction_changes_nothing(variant):
    model = make_model(variant, K).eval()
    b = random_batch(B, K)
    a, c, _, _ = corrected(model, b, [])
    for k in a:
        assert torch.equal(a[k], c[k]), k


@pytest.mark.parametrize("variant", BELIEF_VARIANTS)
def test_the_belief_is_replaced_only_where_asked(variant):
    model = make_model(variant, K).eval()
    a, c, bc, cm = corrected(model, random_batch(B, K), [J])
    used, hit = c["belief_used"], cm.bool()
    assert torch.equal(used[hit], bc[hit])
    assert torch.equal(used[~hit], a["belief"][~hit])
    assert torch.equal(c["belief"], a["belief"])
    assert torch.equal(c["h"], a["h"])


@pytest.mark.parametrize("variant", ["coupled", "bottleneck"])
def test_coupled_and_bottleneck_act_on_the_replacement(variant):
    model = make_model(variant, K).eval()
    a, c, _, _ = corrected(model, random_batch(B, K), [J])
    assert not torch.allclose(a["action"][:, J], c["action"][:, J])
    others = [t for t in range(K) if t != J]
    assert torch.equal(a["action"][:, others], c["action"][:, others])


@pytest.mark.parametrize("variant", ["parallel", "dt"])
def test_parallel_and_dt_actions_are_unaffected(variant):
    model = make_model(variant, K).eval()
    a, c, _, _ = corrected(model, random_batch(B, K), list(range(K)))
    assert torch.equal(a["action"], c["action"])


def test_belief_override_replaces_the_belief_everywhere():
    model = make_model("bottleneck", K).eval()
    b = random_batch(B, K)
    with torch.no_grad():
        out = forward(model, b, belief_override=torch.zeros(B, K, 2))
    assert torch.equal(out["belief_used"], torch.zeros(B, K, 2))
    assert torch.allclose(out["action"], out["action"][0, 0].expand_as(out["action"]))


def drill(variant, assets, p, correction="oracle"):
    model = make_model(variant, K=5).eval()
    return rollout(model, identity_normaliser(rtg_scale=500.0), [21, 22, 23], SimConfig(pf=correction == "pf",
                   particles=200), target_return=-300.0, correction=correction, p=p, assets=assets, keep=True)


def test_closed_loop_corrects_the_same_decisions_for_every_model(assets):
    runs = {v: drill(v, assets, 0.3) for v in ("coupled", "bottleneck", "parallel")}
    for i in range(3):
        at = runs["coupled"][i]["corrected_at"]
        assert 0 < at.sum() < DECISIONS
        for v in ("bottleneck", "parallel"):
            np.testing.assert_array_equal(runs[v][i]["corrected_at"], at)


def test_closed_loop_share_of_corrected_decisions(assets):
    assert all(w["corrected"] == 0 for w in drill("coupled", assets, 0.0))
    assert all(w["corrected"] == DECISIONS for w in drill("coupled", assets, 1.0))


def test_closed_loop_parallel_drills_the_same_well_when_corrected(assets):
    plain, fixed = drill("parallel", assets, 0.0), drill("parallel", assets, 1.0)
    for w, f in zip(plain, fixed):
        np.testing.assert_array_equal(w["acts"], f["acts"])
        assert (w["rcr"], w["return"]) == (f["rcr"], f["return"])


def test_closed_loop_coupled_steers_differently_when_corrected(assets):
    plain, fixed = drill("coupled", assets, 0.0), drill("coupled", assets, 1.0)
    assert any(not np.allclose(w["acts"], f["acts"]) for w, f in zip(plain, fixed))


def test_filter_correction_needs_the_filter(assets):
    model = make_model("coupled", K=5)
    with pytest.raises(ValueError, match="pf"):
        rollout(model, identity_normaliser(), [1], SimConfig(pf=False), -300.0, correction="pf", p=0.5,
                assets=assets)


def test_filter_correction_uses_the_filter(assets):
    wells = drill("coupled", assets, 1.0, correction="pf")
    for w in wells:
        assert w["corrected"] == DECISIONS and np.isfinite(w["pf_be_base"])
