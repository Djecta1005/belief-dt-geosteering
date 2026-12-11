# Data

The data are not stored in this repository. From the repository root, one command downloads them into the places
the code reads them from; no account is needed:

```bash
python scripts/download_data.py              # to train and evaluate (66 MB)
python scripts/download_data.py --experts    # also for the comparison with human experts (210 MB more)
python scripts/download_data.py --offline    # also for the offline pipeline, scripts/offline/ (2 GB more)
python scripts/download_data.py --runs       # also the paper's trained models and per-well results (170 MB more)
```

Then run the code (see the [main README](../README.md)).

The data are public: the DT data on [Hugging Face, `geosteernaut/belief-dt-geosteering-data`](https://huggingface.co/datasets/geosteernaut/belief-dt-geosteering-data)
([doi:10.57967/hf/12369](https://doi.org/10.57967/hf/12369)), and the expert data on
[Zenodo, doi:10.5281/zenodo.15190744](https://doi.org/10.5281/zenodo.15190744) (Alyaev and Cheraghi, 2025, *10,000
Interpretations and Decisions from the Geosteering World Cup 2021*; please cite it if you use them).
