import numpy as np
import pytest

from src.selection.baselines import coreset_select, random_select, topk_select
from src.utils.seed import make_rng


def unit_rows(n, d=16, seed=0):
    x = make_rng(seed).normal(size=(n, d)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def coreset_reference(E, L, budget):
    """Slow, obviously-correct k-center greedy: recompute every distance from scratch each step."""
    centers = [l for l in L]
    picked = []
    for _ in range(budget):
        best, best_d = None, -np.inf
        for i, e in enumerate(E):
            if i in picked:
                continue
            d = min((1.0 - float(e @ c) for c in centers), default=np.inf)
            if d > best_d + 1e-9:
                best, best_d = i, d
        picked.append(best)
        centers.append(E[best])
    return np.array(picked)


SELECTORS = {
    "random": lambda n, b, s: random_select(n, b, s),
    "topk": lambda n, b, s: topk_select(make_rng(1).random(n), b),
    "coreset": lambda n, b, s: coreset_select(unit_rows(n), unit_rows(5, seed=9), b),
}


@pytest.mark.parametrize("name", SELECTORS)
@pytest.mark.parametrize("n,budget", [(50, 1), (50, 10), (50, 50), (200, 20)])
def test_unique_in_range_and_deterministic(name, n, budget):
    a = SELECTORS[name](n, budget, 3)
    b = SELECTORS[name](n, budget, 3)
    assert len(a) == budget and len(np.unique(a)) == budget
    assert a.min() >= 0 and a.max() < n
    assert np.array_equal(a, b)


@pytest.mark.parametrize("bad", [0, 51])
def test_invalid_budget_raises(bad):
    for fn in (lambda: random_select(50, bad, 0), lambda: topk_select(np.zeros(50), bad),
               lambda: coreset_select(unit_rows(50), unit_rows(2), bad)):
        with pytest.raises(ValueError):
            fn()


def test_random_depends_on_seed():
    assert not np.array_equal(random_select(1000, 10, 0), random_select(1000, 10, 1))


def test_topk_picks_highest_with_stable_ties():
    s = np.array([0.1, 0.9, 0.5, 0.9, 0.2])
    assert topk_select(s, 3).tolist() == [1, 3, 2]


@pytest.mark.parametrize("seed", range(5))
def test_coreset_matches_slow_reference(seed):
    E, L = unit_rows(60, seed=seed), unit_rows(4, seed=100 + seed)
    assert coreset_select(E, L, 12).tolist() == coreset_reference(E, L, 12).tolist()


def test_coreset_without_labeled_set():
    E = unit_rows(30)
    picked = coreset_select(E, np.zeros((0, 16), dtype=np.float32), 5)
    assert picked[0] == 0 and picked.tolist() == coreset_reference(E, [], 5).tolist()


def test_coreset_prefers_far_points():
    # Two tight clusters; labelled set covers cluster A, so the first pick must come from cluster B.
    a = np.tile([1.0, 0.0], (10, 1)) + make_rng(0).normal(0, 0.01, (10, 2))
    b = np.tile([0.0, 1.0], (10, 1)) + make_rng(1).normal(0, 0.01, (10, 2))
    E = np.vstack([a, b]).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    assert coreset_select(E, E[:1], 1)[0] >= 10
