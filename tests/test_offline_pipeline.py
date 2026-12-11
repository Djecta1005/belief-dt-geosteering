import importlib.util
import json

import numpy as np
import pandas as pd
import pytest

from conftest import check_run, run_script

pytestmark = pytest.mark.e2e


def run(world, *args):
    return check_run(run_script(list(args), world.data, world.artifacts))


@pytest.fixture(scope="module")
def ddrl(offline_world):
    run(offline_world, "scripts/offline/01_prepare_data.py", "--dataset", "ddrl")
    return offline_world.processed / "ddrl.npz"


@pytest.fixture(scope="module")
def expert(offline_world):
    run(offline_world, "scripts/offline/01_prepare_data.py", "--dataset", "expert")
    return offline_world.processed / "expert.npz"


def test_ddrl_preparation(ddrl):
    d = np.load(ddrl, allow_pickle=True)
    assert d["states"].shape == (40 * 29, 266)
    assert (d["ep_len"] == 29).all() and len(d["ep_start"]) == 40
    assert d["actions"].min() >= 0 and d["actions"].max() <= 624
    np.testing.assert_allclose(d["belief"].sum(1), 1.0, atol=1e-5)
    for s0, n in zip(d["ep_start"], d["ep_len"]):
        r = d["rewards"][s0:s0 + n]
        np.testing.assert_allclose(d["rtg"][s0:s0 + n], np.cumsum(r[::-1])[::-1], rtol=1e-5, atol=1e-3)


def test_ddrl_preparation_keeps_the_first_episodes(offline_world):
    out = offline_world.processed / "ddrl_10.npz"
    run(offline_world, "scripts/offline/01_prepare_data.py", "--dataset", "ddrl", "--max-episodes", "10",
        "--out", str(out))
    assert len(np.load(out)["ep_start"]) == 10


@pytest.mark.parametrize("belief", ["point", "pf"])
def test_expert_preparation(offline_world, belief):
    out = offline_world.processed / f"expert_{belief}_5.npz"
    run(offline_world, "scripts/offline/01_prepare_data.py", "--dataset", "expert", "--expert-belief", belief,
        "--max-episodes", "5", "--out", str(out))
    d = np.load(out, allow_pickle=True)
    assert len(d["ep_start"]) == 5
    assert d["states"].shape == (int(d["ep_len"].sum()), 56)
    assert np.isfinite(d["belief"]).all()
    assert (d["belief_std"] > 0).any() == (belief == "pf")


def test_expert_preparation_reads_both_rounds(expert):
    d = np.load(expert, allow_pickle=True)
    assert len(d["ep_start"]) == 24 and (d["ep_len"] == 8).all()


def test_four_variants(offline_world, ddrl):
    out = run(offline_world, "scripts/offline/03_run_experiments.py", "--epochs", "1", "--seeds", "0",
              "--device", "cpu")
    assert "SUMMARY" in out
    summary = json.loads((offline_world.artifacts / "results" / "ddrl_continuous_summary.json").read_text())
    assert set(summary["summary"]) == {"dt", "parallel", "coupled", "bottleneck"}


@pytest.mark.parametrize("extra", [
    ["--model", "trajectory_transformer"],
    ["--belief-mode", "gaussian", "--action", "discrete"],
    ["--dataset", "expert", "--top-frac", "0.5"],
], ids=["trajectory_transformer", "gaussian_discrete", "expert"])
def test_single_models(offline_world, ddrl, expert, extra):
    name = "run_" + "_".join(a.strip("-") for a in extra)
    run(offline_world, "scripts/offline/02_train.py", "--epochs", "1", "--device", "cpu", "--out", name, *extra)
    metrics = json.loads((offline_world.artifacts / "runs" / name / "test_metrics.json").read_text())
    assert metrics and all(np.isfinite(v) for v in metrics.values())


def test_belief_correction(offline_world, ddrl):
    run(offline_world, "scripts/offline/04_belief_correction.py", "--epochs", "1", "--seeds", "0", "--device", "cpu")
    table = json.loads((offline_world.artifacts / "results" / "ddrl_belief_correction.json").read_text())
    assert set(table) == {"dt", "coupled", "bottleneck"}
    assert set(table["coupled"]) == {"0.0", "0.05", "0.1", "0.2"}


def test_export_table(offline_world, expert):
    csv = offline_world.root / "expert.csv"
    run(offline_world, "scripts/offline/05_export_table.py", str(expert), "--csv", str(csv), "--no-state")
    assert len(pd.read_csv(csv)) == len(np.load(expert, allow_pickle=True)["states"])


def test_offline_scripts_fail_clearly_without_data(tmp_path):
    res = run_script(["scripts/offline/01_prepare_data.py", "--dataset", "ddrl"], tmp_path / "data", tmp_path)
    assert res.returncode != 0
    assert "download_data.py" in res.stderr


@pytest.mark.parametrize("script", ["sim", "offline"])
def test_wandb_option(offline_world, world, ddrl, script):
    if script == "sim":
        args = ["scripts/sim/01_train.py", "--variant", "dt", "--context", "5", "--epochs", "1", "--eval-every", "1",
                "--val-wells", "1", "--device", "cpu", "--npz", str(world.npz), "--wandb"]
        res = run_script(args, world.data, world.artifacts)
    else:
        args = ["scripts/offline/02_train.py", "--epochs", "1", "--device", "cpu", "--out", "wandb_run", "--wandb"]
        res = run_script(args, offline_world.data, offline_world.artifacts)
    if importlib.util.find_spec("wandb") is None:
        assert res.returncode != 0 and "pip install" in res.stderr
    else:
        check_run(res)
