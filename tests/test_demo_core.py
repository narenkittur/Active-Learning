"""Module 12: demo logic on a small synthetic pool, plus checks against the real Colab files when present."""
import json
import math

import numpy as np
import pytest

from src import demo_core as D
from src.selection.baselines import random_select, topk_select
from src.selection.greedy import equal_potential_alpha, lazy_greedy
from src.utils.seed import derive_seed, make_rng
from tests.conftest import REPO_ROOT

P, B, DIM, N_LAB, H = 40, 5, 16, 6, 24


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


@pytest.fixture
def dirs(tmp_path):
    rng = make_rng(0)
    data, res = tmp_path / "data", tmp_path / "results"
    data.mkdir()
    (res / "scores").mkdir(parents=True)
    (res / "selected").mkdir()
    n_rows = 10 + P  # rows 0-9 "initial", 10.. pool
    np.save(data / "images.npy", rng.integers(0, 256, size=(n_rows, H, H, 3), dtype=np.uint8))
    labels = rng.integers(0, 3, size=n_rows)
    np.save(data / "labels.npy", labels)
    (data / "splits.json").write_text(json.dumps({
        "classes": ["Tomato___Bacterial_spot", "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___healthy"],
        "pool": list(range(10, n_rows)), "initial_labeled": list(range(10)), "test": []}))
    specs = [{"type": "clean"} if i % 2 == 0 else
             {"type": ["brightness", "blur", "occlusion"][i % 3], "severity": 1 + i % 3, "seed": i} for i in range(P)]
    (data / "manifest.json").write_text(json.dumps({"pool": specs}))
    U, w = rng.random(P), rng.random(P)
    emb, lab = unit(rng.normal(size=(P, DIM))).astype(np.float32), unit(rng.normal(size=(N_LAB, DIM))).astype(np.float32)
    np.savez(res / "scores" / "full_s0_r0.npz", pool_positions=np.arange(P), U=U, w=w, w_raw=w,
             probs=np.full((P, 3), 1 / 3), emb_pool=emb, emb_labeled=lab, score_time_s=np.array(1.0))
    (res / "selected" / "uncertainty_s0_r0.json").write_text(json.dumps(
        {"strategy": "uncertainty", "seed": 0, "round": 0, "pool_positions": topk_select(U, B).tolist()}))
    return res, data, labels


@pytest.fixture
def inst(dirs):
    res, data, _ = dirs
    return D.load_instance(res, data, seed=0, budget=B)


def test_available_seeds(dirs):
    assert D.available_seeds(dirs[0]) == [0]


def test_load_instance_maps_saved_picks_and_alpha(inst):
    assert inst.n == P and len(inst.emb_labeled) == N_LAB
    assert np.array_equal(inst.saved["uncertainty"], D.pick(inst, "uncertainty"))
    assert set(inst.saved) == {"uncertainty"}
    assert inst.alpha_default == pytest.approx(equal_potential_alpha(inst.U, inst.w, inst.emb, inst.emb_labeled,
                                                                     1.0, B, center=True))
    assert inst.ctype[0] == "clean" and inst.severity[0] == 0 and inst.ctype[1] != "clean"


def test_pick_matches_the_al_loop(inst):
    for s in D.DEMO_STRATEGIES:
        idx = D.pick(inst, s)
        assert len(idx) == B and len(set(idx.tolist())) == B and idx.min() >= 0 and idx.max() < P
    assert np.array_equal(D.pick(inst, "random"), random_select(P, B, derive_seed(0, 0, 1)))
    full = lazy_greedy(D.objective(inst, inst.alpha_default), B).indices
    assert np.array_equal(D.pick(inst, "full"), full)
    with pytest.raises(ValueError):
        D.pick(inst, "nope")


def test_describe_is_consistent_with_the_objective(inst):
    a = inst.alpha_default
    picks = {s: D.pick(inst, s) for s in D.DEMO_STRATEGIES}
    rows = {r["strategy"]: r for r in D.describe(inst, picks, a)}
    obj = D.objective(inst, a)
    for s, r in rows.items():
        assert r["f"] == pytest.approx(obj.value(picks[s]))
        assert r["coverage_gain"] >= -1e-12 and 0 <= r["corrupted"] <= 1
    assert rows["uncertainty"]["overlap_top_u"] == B
    assert rows["full"]["f_gain"] == pytest.approx(lazy_greedy(obj, B).gain)


def test_race_lazy_equals_naive(inst):
    nv, lz = D.race_one(inst, "naive"), D.race_one(inst, "lazy")
    assert lz["value"] == pytest.approx(nv["value"], abs=1e-6)
    assert np.array_equal(np.sort(lz["indices"]), np.sort(nv["indices"]))
    assert nv["gain_evals"] > lz["gain_evals"]
    s1, s2 = D.race_one(inst, "stochastic", seed=3), D.race_one(inst, "stochastic", seed=3)
    assert np.array_equal(s1["indices"], s2["indices"])
    with pytest.raises(ValueError):
        D.race_one(inst, "quantum")


def test_guarantee_holds_and_is_reproducible(inst):
    g1, g2 = D.guarantee(inst, n=12, budget=3, instance=0), D.guarantee(inst, n=12, budget=3, instance=0)
    assert g1["subsets"] == math.comb(12, 3)
    assert g1["ratio"]["greedy"] >= D.BOUND - 1e-9
    assert all(v <= 1 + 1e-9 for v in g1["ratio"].values())
    assert np.array_equal(g1["greedy_indices"], g2["greedy_indices"]) and g1["ratio"] == g2["ratio"]
    g3 = D.guarantee(inst, n=12, budget=3, instance=1)
    assert not np.array_equal(np.sort(g1["opt_indices"]), np.sort(g3["opt_indices"])) or g1["opt"] != g3["opt"]


def test_tsne_is_cached(inst, tmp_path, monkeypatch):
    xy, xy_lab = D.tsne_coords(inst, tmp_path / "cache")
    assert xy.shape == (P, 2) and xy_lab.shape == (N_LAB, 2)
    import sklearn.manifold

    def boom(*a, **k):
        raise AssertionError("t-SNE recomputed despite the cache")
    monkeypatch.setattr(sklearn.manifold, "TSNE", boom)
    again, _ = D.tsne_coords(inst, tmp_path / "cache")
    assert np.array_equal(xy, again)


def test_sample_positions_seeded(inst):
    a, b = D.sample_positions(inst, 6, seed=0, shuffle=0), D.sample_positions(inst, 6, seed=0, shuffle=0)
    assert np.array_equal(a, b) and len(set(a.tolist())) == 6
    assert not np.array_equal(a, D.sample_positions(inst, 6, seed=0, shuffle=1))


def test_corruption_showcase_rows(dirs, inst):
    imgs = D.PoolImages(dirs[1])
    leaf = D.clean_leaf(inst, seed=0, pick=0)
    assert inst.ctype[np.searchsorted(inst.pool_positions, leaf)] == "clean"
    assert D.clean_leaf(inst, seed=0, pick=0) == leaf
    img = imgs.image(leaf)
    rows = D.corruption_showcase(img, seed=0)
    names = [r[0] for r in rows]
    assert names == ["Brightness (darker)", "Brightness (brighter)", "Blur", "Occlusion", "Unseen types"]
    for name, cells in rows[:-1]:
        assert [c for c, _ in cells] == ["Clean", "Severity 1", "Severity 2", "Severity 3", "Severity 4"]
        assert np.array_equal(cells[0][1], img) and all(x.shape == img.shape for _, x in cells)
        assert all(not np.array_equal(x, img) for _, x in cells[1:]), name
    dark, bright = rows[0][1][1][1], rows[1][1][1][1]
    assert dark.mean() < img.mean() < bright.mean()
    assert [c for c, _ in rows[-1][1]] == ["Clean", "Motion blur", "Gaussian noise"]


def test_corruption_counts(inst):
    c = D.corruption_counts(inst)
    assert sum(c.values()) == P and c["clean"] == P // 2


def test_pool_images_apply_corruption_and_read_classes_through_oracle(dirs):
    _, data, labels = dirs
    imgs = D.PoolImages(data)
    raw = np.load(data / "images.npy")
    assert np.array_equal(imgs.image(0), raw[10])            # clean: unchanged
    assert not np.array_equal(imgs.image(1), raw[11])        # corrupted on load
    assert imgs.tag(0) == "clean" and "sev" in imgs.tag(1)
    names = imgs.display_classes([0, 1, 2])
    expected = [["Bacterial spot", "Yellow leaf curl", "healthy"][labels[10 + i]] for i in range(3)]
    assert names == expected


def test_demo_core_has_no_streamlit_import():
    src = (REPO_ROOT / "src" / "demo_core.py").read_text(encoding="utf-8")
    assert "import streamlit" not in src


# ---------------------------------------------------------------- real Colab files (skipped if absent)
REAL = REPO_ROOT / "results" / "scores" / "full_s0_r0.npz"
needs_real = pytest.mark.skipif(not (REAL.exists() and (REPO_ROOT / "data" / "images.npy").exists()),
                                reason="real Colab scores / data not on this machine")


@needs_real
def test_demo_reproduces_colab_selection():
    for seed in D.available_seeds(REPO_ROOT / "results"):
        inst = D.load_instance(REPO_ROOT / "results", REPO_ROOT / "data", seed)
        diag = json.loads((REPO_ROOT / "results" / "selected" / f"full_s{seed}_r0.json").read_text())["diagnostics"]
        assert inst.alpha_default == pytest.approx(diag["alpha"], rel=1e-9)
        for s, saved in inst.saved.items():
            assert np.array_equal(D.pick(inst, s), saved), f"{s} seed {seed} differs from Colab"


@needs_real
def test_every_demo_page_runs():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(REPO_ROOT / "src" / "demo_app.py"), default_timeout=300)
    at.run()
    assert not at.exception
    # Each page is run as its own script: AppTest.switch_page cannot match pages that set a custom
    # url_path, and silently stays on the default page.
    for page in ("p1_pool", "p2_map", "p3_algorithm", "p4_results"):
        at = AppTest.from_file(str(REPO_ROOT / "src" / "demo_pages" / f"{page}.py"), default_timeout=300)
        at.run()
        assert not at.exception, (page, [e.value for e in at.exception])
        assert len(at.markdown) >= 1, page
    assert len(at.tabs) == 3  # results page: summary, per corruption, picks
