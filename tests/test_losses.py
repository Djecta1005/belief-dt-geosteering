import math

import numpy as np
import pytest
import torch

from geosteering_dt.eval.closed_loop import Normaliser
from geosteering_dt.training.losses import action_loss, belief_loss, joint_loss
from geosteering_dt.training.sim_windows import GpuWindows, fit_normaliser, window_index

T = lambda x: torch.tensor(x, dtype=torch.float32)


def test_action_loss_is_the_squared_error_summed_over_both_actions():
    pred = T([[[1.0, 2.0], [0.0, 0.0], [3.0, 1.0]]])
    target = T([[[0.0, 0.0], [5.0, 5.0], [1.0, 1.0]]])
    mask = T([[1, 0, 1]])
    assert float(action_loss(pred, target, None, mask, "continuous")) == pytest.approx(4.5)


def test_the_average_is_over_the_valid_positions_of_the_whole_batch():
    pred = torch.zeros(2, 4, 2)
    target = torch.zeros(2, 4, 2)
    target[0, 3] = T([2.0, 2.0])
    mask = T([[0, 0, 0, 1], [1, 1, 1, 1]])
    assert float(action_loss(pred, target, None, mask, "continuous")) == pytest.approx(1.6)


def test_belief_loss_is_the_squared_error_of_the_standardised_belief():
    arr = {"states": np.zeros((3, 28), np.float32), "rtg": np.array([-3.0, -2.0, -1.0]),
           "belief": np.array([[7.5, 7.5], [9.5, 3.5], [5.5, 15.5]], np.float32),
           "actions_ct": np.zeros((3, 2), np.float32), "ep_start": np.array([0]), "ep_len": np.array([3])}
    norm = Normaliser(np.zeros(28, np.float32), np.ones(28, np.float32), 3.0, np.array([7.5, 7.5], np.float32),
                      np.array([2.0, 4.0], np.float32))
    b = GpuWindows(arr, norm, "cpu").batch(torch.as_tensor(window_index(arr, [0], 3))[-1:])
    torch.testing.assert_close(b["belief"][0], T([[0.0, 0.0], [1.0, -1.0], [-1.0, 2.0]]))
    pred = b["belief"] + T([0.5, 0.5])
    assert float(belief_loss(pred, b["belief"], b["mask"])) == pytest.approx(0.5)
    torch.testing.assert_close(b["rtg"][0], T([-1.0, -2 / 3, -1 / 3]))


def test_joint_loss_adds_lambda_times_the_belief_loss():
    out = {"action": T([[[1.0, 1.0]]]), "belief": T([[[0.0, 3.0]]])}
    batch = {"act_target_ct": T([[[0.0, 0.0]]]), "act_target": torch.zeros(1, 1, dtype=torch.long),
             "belief": T([[[0.0, 0.0]]]), "mask": T([[1.0]])}
    total, parts = joint_loss(out, batch, "continuous", lambda_belief=0.5)
    assert float(parts["action"]) == pytest.approx(2.0)
    assert float(parts["belief"]) == pytest.approx(9.0)
    assert float(total) == pytest.approx(2.0 + 0.5 * 9.0)


def test_the_decision_transformer_has_no_belief_term():
    out = {"action": T([[[1.0, 1.0]]])}
    batch = {"act_target_ct": T([[[0.0, 0.0]]]), "act_target": torch.zeros(1, 1, dtype=torch.long),
             "belief": T([[[0.0, 5.0]]]), "mask": T([[1.0]])}
    total, parts = joint_loss(out, batch, "continuous", lambda_belief=1.0)
    assert float(total) == pytest.approx(2.0) and "belief" not in parts


def test_gaussian_belief_loss_is_the_negative_log_likelihood():
    pred, target, mask = T([[[0.0, 0.0]]]), T([[[2.0, 1.0]]]), T([[1.0]])
    logvar = T([[[0.0, math.log(4.0)]]])
    expected = 0.5 * 4.0 + 0.5 * (0.25 + math.log(4.0))
    assert float(belief_loss(pred, target, mask, logvar=logvar)) == pytest.approx(expected, rel=1e-6)


def test_normaliser_statistics_by_hand():
    arr = {"states": np.array([[1.0] * 28, [3.0] * 28, [100.0] * 28], np.float32),
           "rtg": np.array([-4.0, -2.0, -50.0]), "belief": np.array([[5, 10], [7, 8], [0, 0]], np.float32),
           "ep_start": np.array([0, 2]), "ep_len": np.array([2, 1])}
    norm = fit_normaliser(arr, [0])
    np.testing.assert_allclose(norm.state_mean, 2.0)
    np.testing.assert_allclose(norm.state_std, 1.0 + 1e-6)
    assert norm.rtg_scale == 4.0
    np.testing.assert_allclose(norm.belief_mean, [6.0, 9.0])
    np.testing.assert_allclose(norm.belief_std, [1.0 + 1e-6, 1.0 + 1e-6])
