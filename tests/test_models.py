import numpy as np
import pytest
import torch

from conftest import BELIEF_VARIANTS, VARIANTS, identity_normaliser, make_model, random_batch
from geosteering_dt.eval.closed_loop import DECISIONS, load_checkpoint, rollout, save_checkpoint
from geosteering_dt.sim import SimConfig
from geosteering_dt.training.losses import joint_loss
from geosteering_dt.training.sim_windows import GpuWindows, forward, window_index

B, K = 4, 6


def run(model, b, **kw):
    return forward(model, b, **kw)


@pytest.mark.parametrize("variant", VARIANTS)
def test_output_shapes_and_finite_values(variant):
    model = make_model(variant, K).eval()
    out = run(model, random_batch(B, K))
    assert out["action"].shape == (B, K, 2)
    assert out["h"].shape == (B, K, model.cfg.hidden_size)
    assert torch.isfinite(out["action"]).all() and torch.isfinite(out["h"]).all()
    if variant == "dt":
        assert "belief" not in out and not model.use_belief
    else:
        assert out["belief"].shape == (B, K, 2) and torch.isfinite(out["belief"]).all()


@pytest.mark.parametrize("variant", VARIANTS)
def test_every_parameter_gets_a_finite_gradient(variant):
    model = make_model(variant, K).train()
    b = random_batch(B, K)
    loss, parts = joint_loss(run(model, b), b, "continuous", lambda_belief=1.0)
    loss.backward()
    assert torch.isfinite(loss)
    for name, p in model.named_parameters():
        assert p.grad is not None, f"{name} gets no gradient"
        assert torch.isfinite(p.grad).all(), name
    assert ("belief" in parts) == (variant != "dt")


@pytest.mark.parametrize("variant", VARIANTS)
def test_training_steps_lower_the_loss(variant):
    model = make_model(variant, K).train()
    b = random_batch(16, K, seed=1)
    b["belief"] = b["states"][..., :2].clone()
    b["act_target_ct"] = 0.5 * b["belief"].flip(-1)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    for _ in range(60):
        loss, _ = joint_loss(run(model, b), b, "continuous", lambda_belief=1.0)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.25)
        opt.step()
        losses.append(float(loss.detach()))
    assert np.mean(losses[-5:]) < 0.5 * np.mean(losses[:5])


@pytest.mark.parametrize("variant", VARIANTS)
def test_saved_and_loaded_model_predicts_the_same(variant, tmp_path):
    model = make_model(variant, K)
    model.train()
    b = random_batch(B, K)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(3):
        loss, _ = joint_loss(run(model, b), b, "continuous", 1.0)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    norm = identity_normaliser(rtg_scale=123.0)
    save_checkpoint(tmp_path / "best.pt", model, norm, target_return=-456.0, meta={"variant": variant}, epoch=3)
    loaded, norm2, ck = load_checkpoint(tmp_path / "best.pt")
    assert not loaded.training and loaded.variant == variant and loaded.K == K
    assert ck["target_return"] == -456.0 and ck["epoch"] == 3 and norm2.rtg_scale == 123.0
    with torch.no_grad():
        a, c = run(model, b), run(loaded, b)
    for k in a:
        assert torch.equal(a[k], c[k]), k


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("t", [0, 2, K - 1])
def test_prediction_ignores_its_own_action_and_the_future(variant, t):
    model = make_model(variant, K).eval()
    b = random_batch(B, K)
    changed = {k: v.clone() for k, v in b.items()}
    g = torch.Generator().manual_seed(9)
    changed["act_target_ct"][:, t:] = torch.randn(B, K - t, 2, generator=g) * 5
    changed["states"][:, t + 1:] = torch.randn(B, K - t - 1, 28, generator=g) * 5
    changed["rtg"][:, t + 1:] = torch.randn(B, K - t - 1, generator=g) * 5
    with torch.no_grad():
        a, c = run(model, b), run(model, changed)
    for k in ("action", "belief", "h"):
        if k in a:
            torch.testing.assert_close(a[k][:, :t + 1], c[k][:, :t + 1], rtol=0, atol=1e-6)
            assert not torch.allclose(a[k][:, t + 1:], c[k][:, t + 1:]) or t == K - 1


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("token", ["states", "rtg", "previous action"])
def test_prediction_reads_the_present_and_the_past(variant, token):
    model = make_model(variant, K).eval()
    b = random_batch(B, K)
    t = 3
    changed = {k: v.clone() for k, v in b.items()}
    if token == "previous action":
        changed["act_target_ct"][:, t - 1] += 3.0
    else:
        changed[token][:, t] += 3.0
    with torch.no_grad():
        a, c = run(model, b), run(model, changed)
    assert not torch.allclose(a["action"][:, t], c["action"][:, t])


def test_training_windows_are_left_padded_with_zeros():
    arr = {"states": np.arange(2 * 29 * 28, dtype=np.float32).reshape(-1, 28) + 1,
           "rtg": -np.arange(1, 59, dtype=np.float64), "belief": np.ones((58, 2), np.float32),
           "actions_ct": np.ones((58, 2), np.float32), "ep_start": np.array([0, 29]), "ep_len": np.array([29, 29])}
    data = GpuWindows(arr, identity_normaliser(), "cpu")
    idx = torch.as_tensor(window_index(arr, [1], 5))
    assert idx.shape == (29, 5)
    b = data.batch(idx[1:2])
    assert idx[1].tolist() == [-1, -1, -1, 29, 30]
    assert b["mask"].tolist() == [[0, 0, 0, 1, 1]]
    assert b["timesteps"].tolist() == [[0, 0, 0, 0, 1]]
    assert (b["states"][0, :3] == 0).all() and (b["rtg"][0, :3] == 0).all()
    assert (b["act_target_ct"][0, :3] == 0).all() and (b["belief"][0, :3] == 0).all()
    torch.testing.assert_close(b["states"][0, 3:], torch.as_tensor(arr["states"][29:31]))
    assert idx[10].tolist() == [35, 36, 37, 38, 39]


@pytest.mark.parametrize("variant", VARIANTS)
def test_closed_loop_sees_what_training_sees(variant, assets):
    model = make_model(variant, K=5).eval()
    norm = identity_normaliser(rtg_scale=500.0)
    wells = rollout(model, norm, [3, 4], SimConfig(pf=False), target_return=-300.0, assets=assets, keep=True)
    arr = {"states": np.concatenate([w["obs"] for w in wells]), "rtg": np.concatenate([w["rtg"] for w in wells]),
           "actions_ct": np.concatenate([w["acts"] for w in wells]),
           "belief": np.zeros((2 * DECISIONS, 2), np.float32),
           "ep_start": np.array([0, DECISIONS]), "ep_len": np.array([DECISIONS, DECISIONS])}
    data = GpuWindows(arr, identity_normaliser(), "cpu")
    with torch.no_grad():
        out = forward(model, data.batch(torch.as_tensor(window_index(arr, [0, 1], 5))))
    torch.testing.assert_close(out["action"][:, -1].clamp(-4, 4), torch.as_tensor(arr["actions_ct"]),
                               rtol=0, atol=1e-5)
    if model.use_belief:
        torch.testing.assert_close(out["belief"][:, -1].double(),
                                   torch.as_tensor(np.concatenate([w["b_pred"] for w in wells])), rtol=0, atol=1e-5)


@pytest.mark.parametrize("variant", BELIEF_VARIANTS)
def test_padded_positions_do_not_count_in_the_loss(variant):
    model = make_model(variant, K).eval()
    b = random_batch(B, K)
    b["mask"][:, :2] = 0
    changed = {k: v.clone() for k, v in b.items()}
    changed["act_target_ct"][:, :2] += 100.0
    changed["belief"][:, :2] -= 100.0
    with torch.no_grad():
        out = run(model, b)
        l1, _ = joint_loss(out, b, "continuous", 1.0)
        l2, _ = joint_loss(out, changed, "continuous", 1.0)
    assert float(l1) == float(l2)
