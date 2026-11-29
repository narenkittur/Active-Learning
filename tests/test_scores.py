"""Module 3 tests: score functions, probing, caching. Random-weight model, 64x64 images."""
import numpy as np
import pytest
import torch

from src.data import corruptions as C
from src.data.datasets import ImageSet
from src.model.net import build_model
from src.model.train import load_model, save_model
from src.scoring.scores import (SCORE_KEYS, ProbedSet, compute_scores, kl_divergence, load_or_compute_scores,
                                load_scores, normalize_by_max, normalized_entropy, probe_seed, save_scores)
from src.utils.seed import make_rng

SIZE = 64


@pytest.fixture(scope="module")
def setup():
    rng = make_rng(0)
    images = rng.integers(0, 256, size=(12, SIZE, SIZE, 3), dtype=np.uint8)
    pool_rows = np.arange(4, 12)
    pool_specs = [C.clean_spec(), C.make_spec("blur", 2, 1)] * 4
    pool = ImageSet(images, pool_rows, pool_specs)
    labeled = ImageSet(images, np.arange(4), [C.clean_spec()] * 4)
    model = build_model("all", num_classes=10, seed=0, pretrained=False).eval()
    scores = compute_scores(model, pool, labeled, pool_positions=np.arange(8), batch_items=3)
    return images, pool, labeled, model, scores


# ------------------------------------------------ pure functions
def test_normalized_entropy_bounds():
    assert normalized_entropy(np.full((1, 10), 0.1))[0] == pytest.approx(1.0)
    assert normalized_entropy(np.eye(10)[[3]])[0] == pytest.approx(0.0, abs=1e-6)
    p = make_rng(1).dirichlet(np.ones(10), size=100)
    u = normalized_entropy(p)
    assert (u >= 0).all() and (u <= 1).all()


def test_kl_divergence():
    p = make_rng(2).dirichlet(np.ones(10), size=50)
    q = make_rng(3).dirichlet(np.ones(10), size=50)
    assert np.allclose(kl_divergence(p, p), 0, atol=1e-6)
    assert (kl_divergence(p, q) > 0).all()
    # broadcasting [N, 1, C] vs [N, 9, C] -> [N, 9]
    assert kl_divergence(p[:, None], np.stack([q] * 9, axis=1)).shape == (50, 9)
    # matches scipy
    from scipy.stats import entropy
    assert np.allclose(kl_divergence(p, q), entropy(p, q, axis=1), atol=1e-6)


def test_normalize_by_max():
    assert normalize_by_max(np.array([1.0, 2.0, 4.0])).tolist() == [0.25, 0.5, 1.0]
    assert normalize_by_max(np.zeros(3)).tolist() == [0, 0, 0]  # guard against max = 0


# ------------------------------------------------ probing
def test_probed_set_versions(setup):
    _, pool, _, _, _ = setup
    x, i = ProbedSet(pool)[1]
    assert x.shape == (10, 3, SIZE, SIZE) and i == 1
    assert torch.equal(x[0], ProbedSet(pool)[1][0][0])  # deterministic
    assert not torch.equal(x[0], x[1])  # perturbations change the image


def test_probe_seed_depends_only_on_row_and_perturbation():
    assert probe_seed(5, 2) == probe_seed(5, 2)
    assert len({probe_seed(r, k) for r in range(20) for k in range(9)}) == 180


def test_probing_independent_of_subset(setup):
    """Same pool row -> same 9 perturbed versions, whichever subset/order it is scored in."""
    images, pool, _, _, _ = setup
    sub = ImageSet(images, pool.rows[[5, 1]], [pool.specs[5], pool.specs[1]])
    assert torch.equal(ProbedSet(sub)[1][0], ProbedSet(pool)[1][0])


def test_probed_set_rejects_augmented_data(setup):
    images, pool, _, _, _ = setup
    with pytest.raises(ValueError):
        ProbedSet(ImageSet(images, pool.rows, pool.specs, train=True, aug_seed=0))


# ------------------------------------------------ compute_scores
def test_score_shapes_and_ranges(setup):
    *_, s = setup
    assert set(SCORE_KEYS) <= set(s)
    assert s["probs"].shape == (8, 10) and s["emb_pool"].shape == (8, 512) and s["emb_labeled"].shape == (4, 512)
    assert (s["U"] >= 0).all() and (s["U"] <= 1).all()
    assert (s["w"] >= 0).all() and (s["w"] <= 1).all() and s["w"].max() == pytest.approx(1.0)
    norms = np.linalg.norm(np.concatenate([s["emb_pool"], s["emb_labeled"]]), axis=1)
    assert np.allclose(norms, 1, atol=1e-5)
    assert s["pool_positions"].tolist() == list(range(8))


def test_scores_deterministic_and_batch_independent(setup):
    _, pool, labeled, model, s = setup
    s2 = compute_scores(model, pool, labeled, np.arange(8), batch_items=5)
    for k in ("probs", "U", "w", "emb_pool", "emb_labeled"):
        assert np.allclose(s[k], s2[k], atol=1e-5), k


def test_scores_without_labeled_set(setup):
    _, pool, _, model, _ = setup
    s = compute_scores(model, pool, None, np.arange(8))
    assert s["emb_labeled"].shape == (0, 512)


def test_scores_contain_no_labels(setup):
    *_, s = setup
    assert not any("label" in k and k != "emb_labeled" for k in s)


# ------------------------------------------------ cache + checkpoints
def test_cache_roundtrip(setup, tmp_path):
    *_, s = setup
    path = tmp_path / "scores" / "random_s0_r0.npz"
    save_scores(path, s, score_time_s=1.5)
    loaded = load_scores(path)
    for k in SCORE_KEYS:
        assert np.array_equal(loaded[k], s[k]), k
    assert float(loaded["score_time_s"]) == 1.5
    calls = []
    again, secs = load_or_compute_scores(path, lambda: calls.append(1))
    assert not calls and secs == 0.0  # served from the cache, nothing recomputed


def test_load_or_compute_writes_cache(setup, tmp_path):
    *_, s = setup
    path = tmp_path / "x.npz"
    out, secs = load_or_compute_scores(path, lambda: s)
    assert path.exists() and secs >= 0 and np.array_equal(out["U"], s["U"])


def test_checkpoint_roundtrip(setup, tmp_path):
    *_, model, _ = setup
    path = tmp_path / "ckpt" / "m.pt"
    save_model(model, path, seed=0)
    loaded, meta = load_model(path)
    assert meta == {"seed": 0} and loaded.freeze_policy == "all"
    x = torch.randn(2, 3, SIZE, SIZE)
    with torch.no_grad():
        assert torch.allclose(loaded(x), model(x))
