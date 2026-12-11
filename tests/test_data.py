import numpy as np
import pytest

from conftest import REAL_NPZ, needs_real_data
from geosteering_dt.sim import ACTIONS, Assets, Demonstrator
from geosteering_dt.training.sim_windows import fit_normaliser, load_sim, splits, window_index

THICKNESS_FT = 15.0


def check_fields_and_units(arr: dict) -> None:
    n, eps = len(arr["states"]), len(arr["ep_start"])
    assert (arr["ep_len"] == 29).all() and n == 29 * eps
    assert arr["states"].shape == (n, 28) and np.isfinite(arr["states"]).all()
    assert np.abs(arr["states"][:, 26]).max() < np.pi / 2
    np.testing.assert_array_equal(arr["actions_ct"], ACTIONS[arr["actions"]])
    assert np.abs(arr["actions_ct"]).max() <= 4.0
    np.testing.assert_allclose(arr["belief"].sum(1), THICKNESS_FT, atol=1e-3)
    np.testing.assert_allclose(arr["pf_mean"].sum(1), THICKNESS_FT, atol=1e-6)
    agree = arr["in_res"] == (arr["belief"] >= 0).all(1)
    assert agree[np.abs(arr["belief"]).min(1) > 1e-4].all()
    assert np.abs(arr["dip"]).max() < 90
    r = arr["rewards"].reshape(eps, 29)
    np.testing.assert_allclose(arr["rtg"].reshape(eps, 29), np.cumsum(r[:, ::-1], 1)[:, ::-1], rtol=1e-9, atol=1e-6)
    np.testing.assert_allclose(arr["rtg"][arr["ep_start"]], arr["ep_reward"], rtol=1e-5)
    assert len(np.unique(arr["ep_seed"])) == eps


def check_splits(arr: dict) -> None:
    eps = len(arr["ep_start"])
    np.random.seed(123)
    sp = splits(arr)
    np.random.seed(456)
    again = splits(arr)
    for k in sp:
        np.testing.assert_array_equal(sp[k], again[k])
    tr, va, te = sp["train"], sp["val"], sp["test"]
    assert not set(tr) & set(va) and not set(tr) & set(te) and not set(va) & set(te)
    np.testing.assert_array_equal(np.sort(np.concatenate([tr, va, te])), np.arange(eps))
    assert len(va) == len(te) == round(0.1 * eps)
    assert not set(arr["ep_seed"][tr]) & set(arr["ep_seed"][te])
    assert not set(arr["ep_seed"][tr]) & set(arr["ep_seed"][va])
    for name, ep_ids in sp.items():
        own = set(np.concatenate([np.arange(arr["ep_start"][e], arr["ep_start"][e] + 29) for e in ep_ids]).tolist())
        rows = window_index(arr, ep_ids, 20)
        assert set(rows[rows >= 0].tolist()) <= own, name


def test_synthetic_dataset_fields_and_units(world):
    check_fields_and_units(load_sim(world.npz))


def test_synthetic_dataset_splits_share_no_well(world):
    check_splits(load_sim(world.npz))


@needs_real_data
def test_synthetic_dataset_has_the_published_format(world):
    real, synthetic = np.load(REAL_NPZ), np.load(world.npz)
    assert sorted(synthetic.files) == sorted(real.files)
    for k in real.files:
        assert synthetic[k].dtype == real[k].dtype, k
        assert synthetic[k].shape[1:] == real[k].shape[1:], k


@needs_real_data
def test_real_dataset_fields_and_units():
    arr = load_sim(REAL_NPZ)
    assert len(arr["ep_start"]) == 12_000 and len(arr["states"]) == 348_000
    check_fields_and_units(arr)


@needs_real_data
def test_real_dataset_splits_share_no_well():
    arr = load_sim(REAL_NPZ)
    sp = splits(arr)
    assert (len(sp["train"]), len(sp["val"]), len(sp["test"])) == (9_600, 1_200, 1_200)
    check_splits(arr)


def test_normaliser_sees_only_the_training_wells(world):
    arr = load_sim(world.npz)
    sp = splits(arr)
    before = fit_normaliser(arr, sp["train"])
    held_out = np.concatenate([np.arange(arr["ep_start"][e], arr["ep_start"][e] + 29)
                               for e in (*sp["val"], *sp["test"])])
    changed = {k: v.copy() for k, v in arr.items()}
    for k in ("states", "rtg", "belief"):
        changed[k][held_out] = changed[k][held_out] * 10 + 1000
    after = fit_normaliser(changed, sp["train"])
    for k in before.__dict__:
        np.testing.assert_array_equal(getattr(before, k), getattr(after, k))


def test_missing_dataset_says_where_to_get_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_data.py"):
        load_sim(tmp_path / "sim.npz")


def test_dataset_without_a_field_names_it(world, tmp_path):
    arr = load_sim(world.npz)
    np.savez(tmp_path / "bad.npz", **{k: v for k, v in arr.items() if k != "belief"})
    with pytest.raises(ValueError, match="belief"):
        load_sim(tmp_path / "bad.npz")


def test_dataset_with_a_wrong_shape_names_it(world, tmp_path):
    arr = load_sim(world.npz)
    np.savez(tmp_path / "bad.npz", **(arr | {"states": arr["states"][:, :27]}))
    with pytest.raises(ValueError, match="states"):
        load_sim(tmp_path / "bad.npz")


def test_dataset_with_broken_episodes_says_so(world, tmp_path):
    arr = load_sim(world.npz)
    np.savez(tmp_path / "bad.npz", **(arr | {"ep_start": arr["ep_start"] + 1}))
    with pytest.raises(ValueError, match="ep_start"):
        load_sim(tmp_path / "bad.npz")


def test_missing_simulator_files_say_where_to_get_them(tmp_path):
    with pytest.raises(FileNotFoundError, match="gr1.csv.*download_data.py"):
        Assets(tmp_path)
    with pytest.raises(FileNotFoundError, match="dqn_best5.pth.*download_data.py"):
        Demonstrator(tmp_path / "dqn_best5.pth")
