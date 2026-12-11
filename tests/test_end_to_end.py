import json

import numpy as np
import pandas as pd
import pytest
import torch

from conftest import check_run, run_script
from geosteering_dt.eval.closed_loop import load_checkpoint, rollout
from geosteering_dt.sim import Assets, SimConfig
from geosteering_dt.training.sim_windows import load_sim, splits

pytestmark = pytest.mark.e2e
RUN = "coupled_K5_h2_s0"


@pytest.fixture(scope="module")
def trained(world):
    out = check_run(run_script(["scripts/sim/01_train.py", "--variant", "coupled", "--context", "5", "--epochs", "2",
                                "--eval-every", "1", "--val-wells", "2", "--batch", "32", "--device", "cpu",
                                "--npz", str(world.npz)], world.data, world.artifacts))
    return world.artifacts / "runs_sim" / RUN, out


def test_training_writes_a_complete_run(trained):
    run, out = trained
    assert {"best.pt", "last.pt", "history.json", "meta.json"} <= {p.name for p in run.iterdir()}
    history = json.loads((run / "history.json").read_text())
    assert [h["epoch"] for h in history] == [1, 2]
    for h in history:
        assert np.isfinite([h["train/action"], h["train/belief"], h["train/total"], h["val/action_mse"]]).all()
        assert 0.0 <= h["val/rcr"] <= 1.0
    meta = json.loads((run / "meta.json").read_text())
    assert meta["variant"] == "coupled" and meta["context"] == 5 and 0.0 <= meta["best_val_rcr"] <= 1.0
    assert "val RCR" in out


def test_evaluation_reloads_the_model_and_writes_the_results(world, trained):
    run, _ = trained
    out = check_run(run_script(["scripts/sim/02_evaluate.py", "main", "--runs", str(run), "--wells", "2",
                                "--workers", "2", "--device", "cpu", "--npz", str(world.npz)],
                               world.data, world.artifacts))
    assert "RCR" in out and " F " in out
    res = pd.read_csv(world.artifacts / "results" / "main.csv")
    assert sorted(res.run.unique()) == sorted(["demonstrator", RUN])
    assert len(res) == 4
    assert res.rcr.between(0, 1).all() and res.violations.between(0, 29).all()
    model_rows = res[res.run == RUN].sort_values("well")
    assert model_rows[["be_top", "be_base"]].notna().all().all()

    arr = load_sim(world.npz)
    seeds = arr["ep_seed"][splits(arr)["test"][:2]].tolist()
    assert sorted(model_rows.well) == sorted(seeds)
    model, norm, ck = load_checkpoint(run / "best.pt")
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        again = rollout(model, norm, seeds, SimConfig(pf=False, gr_noise_rel=float(arr["gr_noise_rel"])),
                        ck["target_return"], assets=Assets(world.assets_dir))
    finally:
        torch.set_num_threads(threads)
    again = pd.DataFrame(again).sort_values("well")
    for k in ("rcr", "violations", "return", "be_base"):
        np.testing.assert_allclose(again[k].to_numpy(), model_rows[k].to_numpy(), rtol=1e-6, atol=1e-6, err_msg=k)


def test_offline_evaluation_writes_its_results(world, trained):
    run, _ = trained
    check_run(run_script(["scripts/sim/02_evaluate.py", "offline", "--runs", str(run), "--device", "cpu",
                          "--npz", str(world.npz)], world.data, world.artifacts))
    res = pd.read_csv(world.artifacts / "results" / "offline.csv")
    assert len(res) == 1 and np.isfinite(res[["action_mse", "be_top", "be_base"]].to_numpy()).all()


def test_scripts_fail_clearly_without_data(tmp_path):
    res = run_script(["scripts/sim/01_train.py", "--device", "cpu", "--npz", str(tmp_path / "x.npz")],
                     tmp_path, tmp_path, timeout=300)
    assert res.returncode != 0 and "download_data.py" in res.stderr


@pytest.fixture(scope="module")
def shifted(world, trained):
    run, _ = trained
    check_run(run_script(["scripts/sim/02_evaluate.py", "shift", "--runs", str(run), "--wells", "2", "--workers", "2",
                          "--device", "cpu", "--npz", str(world.npz)], world.data, world.artifacts))
    return pd.read_csv(world.artifacts / "results" / "shift.csv")


def test_shift_evaluation_corrects_the_belief(shifted):
    model = shifted[shifted.run == RUN]
    assert set(model.correction) == {"none", "oracle", "pf"}
    assert sorted(model[model.correction != "none"].p.unique()) == [0.05, 0.10, 0.20]
    assert model.groupby(["correction", "p"]).size().eq(2).all()
    assert (shifted.run == "demonstrator").sum() == 2 and shifted.rcr.between(0, 1).all()


def test_ablation_evaluation(world, trained):
    run, _ = trained
    check_run(run_script(["scripts/sim/02_evaluate.py", "ablation", "--runs", str(run), "--wells", "2",
                          "--device", "cpu", "--npz", str(world.npz)], world.data, world.artifacts))
    res = pd.read_csv(world.artifacts / "results" / "ablation.csv")
    assert set(res.ablation) == {"none", "h_t -> mean", "b_t -> mean"} and res.rcr.between(0, 1).all()


def test_figures(world, trained, shifted, tmp_path):
    pytest.importorskip("matplotlib")
    run, _ = trained
    if not (world.artifacts / "results" / "main.csv").exists():
        check_run(run_script(["scripts/sim/02_evaluate.py", "main", "--runs", str(run), "--wells", "2", "--workers",
                              "2", "--device", "cpu", "--npz", str(world.npz)], world.data, world.artifacts))
    out = check_run(run_script(["scripts/sim/04_figures.py", "--npz", str(world.npz), "--out", str(tmp_path)],
                               world.data, world.artifacts))
    assert {"belief_error.pdf", "belief_error.png", "correction.pdf", "correction.png"} <= {p.name for p in
                                                                                         tmp_path.iterdir()}
    assert "skipped context_loss" in out and "skipped experts" in out
    bad = run_script(["scripts/sim/04_figures.py", "nonsense"], world.data, world.artifacts)
    assert bad.returncode != 0 and "unknown figures" in bad.stderr
