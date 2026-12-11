import functools
import importlib.util
import json
import shutil
import threading
import zipfile
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from conftest import DDRL_SUBPATH, ROOT, write_kde_dynamics, write_synthetic_ddrl
from geosteering_dt.data.ddrl_dataset import build_ddrl_arrays
from geosteering_dt.sim import Assets, Demonstrator
from geosteering_dt.training.sim_windows import load_sim

spec = importlib.util.spec_from_file_location("download_data", ROOT / "scripts" / "download_data.py")
download_data = importlib.util.module_from_spec(spec)
spec.loader.exec_module(download_data)


class Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@pytest.fixture
def server(world, tmp_path):
    site = tmp_path / "site"
    (site / "hf").mkdir(parents=True)
    shutil.copy(world.npz, site / "hf" / "sim.npz")
    shutil.copytree(world.assets_dir, site / "hf" / "simulator")
    write_synthetic_ddrl(site / "hf" / "offline" / "decision_transformer_dataset_cleaned.pkl", episodes=3)
    write_kde_dynamics(site / "hf" / "offline" / "kde_dynamics.npz")
    for run in download_data.RUN_NAMES:
        (site / "hf" / "runs" / run).mkdir(parents=True)
        (site / "hf" / "runs" / run / "best.pt").write_bytes(run.encode())
        (site / "hf" / "runs" / run / "meta.json").write_text(json.dumps({"run": run}))
        (site / "hf" / "runs" / run / "history.json").write_text(json.dumps([{"epoch": 1}]))
    (site / "hf" / "results").mkdir()
    for name in download_data.RESULTS:
        (site / "hf" / "results" / f"{name}.csv").write_text(f"run\n{name}\n")
    (site / "zenodo").mkdir()
    for rnd in ("round1", "round2"):
        with zipfile.ZipFile(site / "zenodo" / f"{rnd}.zip", "w") as z:
            z.writestr(f"data/{rnd}/json/Player1.json", "{}")
            z.writestr(f"data/{rnd}/interpretations_csv/answer_{rnd}.csv", "x\n")
            z.writestr(f"data/{rnd}/.DS_Store", "")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(site)))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/"
    httpd.shutdown()


def test_downloaded_data_are_where_the_code_reads_them(server, tmp_path):
    data, processed = tmp_path / "data", tmp_path / "artifacts" / "processed"
    experts = data / "expert-data" / "geosteering-no-10000-geosteering-interpretations-and-decisions-47134fd"
    download_data.download(data, processed, experts, experts=True, hf=server + "hf/", zenodo=server + "zenodo/")
    load_sim(processed / "sim.npz")
    Assets(data / "simulator")
    Demonstrator(data / "simulator" / "dqn_best5.pth")
    assert (experts / "round1" / "json" / "Player1.json").is_file()
    assert (experts / "round1" / "interpretations_csv" / "answer_round1.csv").is_file()
    assert not (experts / "round1" / ".DS_Store").exists()
    assert not list(tmp_path.rglob("*.part"))
    download_data.download(data, processed, experts, experts=True, hf=server + "nowhere/", zenodo=server + "nowhere/")


def test_offline_data_are_where_the_offline_pipeline_reads_them(server, tmp_path):
    data, processed = tmp_path / "data", tmp_path / "artifacts" / "processed"
    experts = data / "expert-data"
    download_data.download(data, processed, experts, offline=True, hf=server + "hf/", zenodo=server + "zenodo/")
    assert len(build_ddrl_arrays(data / DDRL_SUBPATH)["ep_start"]) == 3
    assert float(np.load(processed / "kde_dynamics.npz")["zero_frac"]) == pytest.approx(0.98)
    for rnd in ("round1", "round2"):
        assert (experts / rnd / "json" / "Player1.json").is_file()
    assert not list(tmp_path.rglob("*.part"))


def test_published_models_and_results_are_where_the_evaluation_reads_them(server, tmp_path):
    data, processed = tmp_path / "data", tmp_path / "artifacts" / "processed"
    download_data.download(data, processed, data / "expert-data", runs=True, hf=server + "hf/", zenodo=server + "nowhere/")
    runs = tmp_path / "artifacts" / "paper_runs"
    assert len(download_data.RUN_NAMES) == len(set(download_data.RUN_NAMES)) == 56
    for run in download_data.RUN_NAMES:
        assert (runs / run / "best.pt").read_bytes() == run.encode()
        assert json.loads((runs / run / "meta.json").read_text()) == {"run": run}
        assert (runs / run / "history.json").is_file()
    for name in download_data.RESULTS:
        assert (tmp_path / "artifacts" / "paper_results" / f"{name}.csv").read_text() == f"run\n{name}\n"
    assert not (data / "expert-data").exists()
    assert not list(tmp_path.rglob("*.part"))


def test_the_script_points_to_the_published_data():
    assert download_data.HF == "https://huggingface.co/datasets/geosteernaut/belief-dt-geosteering-data/resolve/main/"
    assert download_data.ZENODO == "https://zenodo.org/records/15190744/files/"
