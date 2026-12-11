import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd
import pytest
import torch

from geosteering_dt.config import ARTIFACTS, PROCESSED_DIR
from geosteering_dt.eval.closed_loop import _eval_chunk
from geosteering_dt.sim.env import ASSETS
from geosteering_dt.training.sim_windows import load_sim, splits

RUNS = ARTIFACTS / "paper_runs"
PUBLISHED = ARTIFACTS / "paper_results" / "main.csv"
WELLS = 200
DEMONSTRATOR_WELLS = 10
TOLERANCE = {"rcr": 0.02, "violations": 0.75, "be_top": 0.3, "be_base": 0.3}
CONFIGS = ("dt_K20_h2", "parallel_K20_h2", "coupled_K20_h2", "coupled_K20_h2_bd", "coupled_K20_h2_bd_ca25",
           "coupled_K20_h2_bpf", "bottleneck_K20_h2", "bottleneck_K20_h2_bd", "bottleneck_K20_h2_bd_ca25")
MODELS = tuple(f"{c}_s{s}" for c in CONFIGS for s in range(4))

published = (PUBLISHED.is_file() and (PROCESSED_DIR / "sim.npz").is_file() and (ASSETS / "gr1.csv").is_file()
             and all((RUNS / m / "best.pt").is_file() for m in MODELS))
pytestmark = pytest.mark.skipif(not published, reason="the published models and results are not downloaded "
                                                      "(python scripts/download_data.py --runs)")


@pytest.fixture(scope="module")
def test_wells():
    arr = load_sim(PROCESSED_DIR / "sim.npz")
    seeds = arr["ep_seed"][splits(arr)["test"][:WELLS]].tolist()
    return seeds, {"gr_noise_rel": float(arr["gr_noise_rel"]), "pf": False}, pd.read_csv(PUBLISHED)


@pytest.fixture(scope="module")
def reproduced(test_wells):
    seeds, sim_kw, _ = test_wells
    jobs = [(str(RUNS / m / "best.pt"), seeds, sim_kw, None, 0.0, {}) for m in MODELS]
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1), mp_context=get_context("spawn")) as pool:
        return {m: pd.DataFrame(rows) for m, rows in zip(MODELS, pool.map(_eval_chunk, jobs))}


def published_rows(paper, model, wells):
    return paper[paper.run == model].set_index("well").loc[list(wells)]


def test_the_published_results_cover_every_model(test_wells):
    _, _, paper = test_wells
    assert set(paper.run) == {"demonstrator", *MODELS}
    assert paper.groupby("run").size().eq(1200).all()


def test_the_demonstrator_reproduces_its_published_results_exactly(test_wells):
    seeds, sim_kw, paper = test_wells
    threads = torch.get_num_threads()
    try:
        ours = pd.DataFrame(_eval_chunk(("demonstrator", seeds[:DEMONSTRATOR_WELLS], sim_kw | {"pf": True}, None, 0.0, {})))
    finally:
        torch.set_num_threads(threads)
    ref = published_rows(paper, "demonstrator", ours.well)
    for c in ("rcr", "violations", "return"):
        np.testing.assert_allclose(ours[c].to_numpy(float), ref[c].to_numpy(float), rtol=1e-9, atol=1e-9, err_msg=c)


@pytest.mark.parametrize("model", MODELS)
def test_a_published_model_reproduces_its_published_averages(test_wells, reproduced, model):
    ours = reproduced[model]
    ref = published_rows(test_wells[2], model, ours.well)
    assert len(ours) == WELLS
    for c, tol in TOLERANCE.items():
        if c in ours and ref[c].notna().all():
            assert abs(ours[c].mean() - ref[c].mean()) <= tol, (c, ours[c].mean(), ref[c].mean())
