import argparse
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosteering_dt.config import DATA_DIR, EXPERT_DIR, PROCESSED_DIR

HF = "https://huggingface.co/datasets/geosteernaut/belief-dt-geosteering-data/resolve/main/"
ZENODO = "https://zenodo.org/records/15190744/files/"
MAIN = {"sim.npz": "processed/sim.npz", "simulator/gr1.csv": "simulator/gr1.csv",
        "simulator/distribution.json": "simulator/distribution.json", "simulator/dqn_best5.pth": "simulator/dqn_best5.pth"}
OFFLINE = {"offline/decision_transformer_dataset_cleaned.pkl": "ddrl-data/decision_transformer_dataset_cleaned.pkl",
           "offline/kde_dynamics.npz": "processed/kde_dynamics.npz"}
CONFIGS = ("dt_K1_h2", "dt_K5_h2", "dt_K10_h2", "dt_K20_h2", "dt_K29_h2", "dt_K20_h4", "parallel_K20_h2", "coupled_K20_h2",
           "coupled_K20_h2_bd", "coupled_K20_h2_bd_ca25", "coupled_K20_h2_bpf", "bottleneck_K20_h2", "bottleneck_K20_h2_bd",
           "bottleneck_K20_h2_bd_ca25")
RUN_NAMES = tuple(f"{c}_s{s}" for c in CONFIGS for s in range(4))
RESULTS = ("main", "offline", "shift", "ablation", "experts_belief", "experts_steer", "experts_action")
RUN_FILES = ("best.pt", "meta.json", "history.json")
RUNS = {f"runs/{r}/{f}": f"paper_runs/{r}/{f}" for r in RUN_NAMES for f in RUN_FILES} \
    | {f"results/{m}.csv": f"paper_results/{m}.csv" for m in RESULTS}


def fetch(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"  have {dest}")
        return
    print(f"  get  {dest}", flush=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url) as r, open(part, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    part.rename(dest)


def fetch_round(rnd: str, expert_dir: Path, zenodo: str = ZENODO) -> None:
    dest = expert_dir / rnd
    if dest.exists():
        print(f"  have {dest}")
        return
    with tempfile.TemporaryDirectory() as tmp:
        zpath = Path(tmp) / f"{rnd}.zip"
        fetch(f"{zenodo}{rnd}.zip?download=1", zpath)
        prefix = f"data/{rnd}/"
        part = dest.with_name(rnd + ".part")
        with zipfile.ZipFile(zpath) as z:
            for name in z.namelist():
                rel = name[len(prefix):]
                if not name.startswith(prefix) or not rel or name.endswith("/") or ".." in Path(rel).parts \
                        or Path(rel).name == ".DS_Store":
                    continue
                out = part / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                with z.open(name) as src, open(out, "wb") as f:
                    shutil.copyfileobj(src, f)
        part.rename(dest)


def download(data_dir: Path, processed_dir: Path, expert_dir: Path, experts: bool = False, offline: bool = False,
             runs: bool = False, hf: str = HF, zenodo: str = ZENODO) -> None:
    artifacts = processed_dir.parent
    where = {"processed": processed_dir, "paper_runs": artifacts / "paper_runs", "paper_results": artifacts / "paper_results"}
    files = MAIN | (OFFLINE if offline else {}) | (RUNS if runs else {})
    for remote, local in files.items():
        head, rest = local.split("/", 1)
        fetch(hf + remote, where.get(head, data_dir / head) / rest)
    if experts or offline:
        fetch_round("round1", expert_dir, zenodo)
    if offline:
        fetch_round("round2", expert_dir, zenodo)


def main():
    ap = argparse.ArgumentParser(description="Download the data into the places the code reads them from; files "
                                             "already in place are kept. No account is needed.")
    ap.add_argument("--experts", action="store_true", help="also the World Cup 2021 round 1 (210 MB, from Zenodo)")
    ap.add_argument("--offline", action="store_true", help="also the offline pipeline's data (1.7 GB, and both World Cup rounds)")
    ap.add_argument("--runs", action="store_true", help="also the paper's 56 trained models and its per-well results")
    args = ap.parse_args()
    download(DATA_DIR, PROCESSED_DIR, EXPERT_DIR, args.experts, args.offline, args.runs)
    print("done")


if __name__ == "__main__":
    main()
