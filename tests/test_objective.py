"""Module 5 tests: the objective is monotone and submodular; gains are exact; naive greedy is correct."""
import itertools
import math

import numpy as np
import pytest

from src.selection.greedy import naive_greedy
from src.selection.objective import Objective, from_scores, similarity
from src.utils.seed import make_rng

TOL = 1e-6


def unit_rows(rng, n, d):
    x = rng.normal(size=(n, d)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def random_instance(seed, n=None, d=8, precompute=True, with_labeled=None, center=None, nonneg=False):
    """Random objective. center=None alternates centring on/off with the seed so the property tests
    cover both; nonneg=True mimics ReLU features (all entries >= 0)."""
    rng = make_rng(seed)
    n = n or int(rng.integers(6, 25))
    n_lab = int(rng.integers(0, 4)) if with_labeled is None else (2 if with_labeled else 0)
    emb, lab = unit_rows(rng, n, d), unit_rows(rng, n_lab, d)
    if nonneg:
        emb, lab = np.abs(emb), np.abs(lab)
    return Objective(U=rng.random(n), w=rng.random(n), emb=emb, emb_labeled=lab,
                     alpha=float(rng.uniform(0, 1)), beta=float(rng.uniform(0.1, 2)), precompute=precompute,
                     center=bool(seed % 2) if center is None else center)


def random_nested_sets(rng, n):
    """A ⊆ B ⊂ V and x ∉ B."""
    perm = rng.permutation(n)
    x = int(perm[0])
    b_size = int(rng.integers(0, n))
    B = perm[1:1 + b_size]
    a_size = int(rng.integers(0, len(B) + 1))
    A = rng.permutation(B)[:a_size]
    return A, B, x


# ------------------------------------------------ similarity
def test_similarity_in_unit_interval_and_symmetric():
    rng = make_rng(0)
    E = unit_rows(rng, 30, 16)
    S = similarity(E, E)
    assert S.min() >= 0 and S.max() <= 1
    assert np.allclose(S, S.T, atol=1e-6) and np.allclose(np.diag(S), 1, atol=1e-5)
    assert similarity(E[:1], -E[:1])[0, 0] == pytest.approx(0, abs=1e-6)  # opposite vectors -> 0, never negative


# ------------------------------------------------ the two properties behind the guarantee
def test_monotone_on_1000_random_cases():
    for case in range(1000):
        obj = random_instance(case)
        rng = make_rng(10_000 + case)
        A, B, x = random_nested_sets(rng, obj.n)
        assert obj.value(list(B) + [x]) >= obj.value(B) - TOL, f"case {case}"


def test_submodular_on_1000_random_cases():
    for case in range(1000):
        obj = random_instance(case)
        rng = make_rng(20_000 + case)
        A, B, x = random_nested_sets(rng, obj.n)
        gain_a = obj.value(list(A) + [x]) - obj.value(A)
        gain_b = obj.value(list(B) + [x]) - obj.value(B)
        assert gain_a >= gain_b - TOL, f"case {case}: gain(A)={gain_a} < gain(B)={gain_b}"


def test_negative_similarity_would_break_monotonicity():
    """Why sim must be shifted to [0, 1]. With raw cosine and max over ∅ := 0, picking a point
    that points away from y makes y's coverage -1 < 0 = its coverage before: f decreases."""
    e = np.array([[1.0, 0.0], [-1.0, 0.0]], dtype=np.float32)
    w = np.array([0.0, 1.0])                          # only y = point 1 matters

    def coverage(sim, S):                              # F(S) = sum_y w(y) * max_{s in S} sim(y, s)
        return float(sum(w[y] * (max(sim[y, s] for s in S) if S else 0.0) for y in range(2)))

    raw = e @ e.T
    assert coverage(raw, [0]) < coverage(raw, [])     # raw cosine: adding point 0 LOWERS F
    shifted = similarity(e, e)
    assert coverage(shifted, [0]) >= coverage(shifted, [])  # shifted similarity: monotone


# ------------------------------------------------ incremental gains == from-scratch differences
@pytest.mark.parametrize("precompute", [True, False])
def test_gains_match_from_scratch(precompute):
    for case in range(50):
        obj = random_instance(case, precompute=precompute)
        rng = make_rng(30_000 + case)
        S = list(rng.permutation(obj.n)[: int(rng.integers(0, obj.n))])
        cur = obj.init_cur()
        for s in S:
            cur = obj.update(cur, s)
        cand = np.setdiff1d(np.arange(obj.n), S)
        expected = [obj.value(S + [int(x)]) - obj.value(S) for x in cand]
        assert np.allclose(obj.gains(cur, cand), expected, atol=1e-5)


def test_matrix_and_on_demand_modes_agree():
    for case in range(20):
        a = random_instance(case, n=40, precompute=True)
        b = random_instance(case, n=40, precompute=False)
        cur = a.init_cur()
        assert np.allclose(a.gains(cur), b.gains(cur), atol=1e-6)
        assert np.allclose(a.update(cur, 3), b.update(cur, 3), atol=1e-6)


def test_empty_value_is_coverage_of_labelled_set():
    obj = random_instance(1, with_labeled=True)
    assert obj.value([]) == pytest.approx(obj.empty_value())
    assert obj.empty_value() > 0
    assert random_instance(1, with_labeled=False).empty_value() == 0.0  # max over ∅ := 0


def test_zero_weights_and_validation():
    rng = make_rng(0)
    E = unit_rows(rng, 5, 4)
    obj = Objective(np.ones(5), np.zeros(5), E, np.zeros((0, 4)), alpha=0.5, beta=1.0)
    assert obj.value([0, 1]) == pytest.approx(1.0)          # coverage term vanishes when W = 0
    assert np.allclose(obj.gains(obj.init_cur()), 0.5)
    with pytest.raises(ValueError):
        Objective(-np.ones(5), np.ones(5), E, np.zeros((0, 4)), 1, 1)
    with pytest.raises(ValueError):
        Objective(np.ones(5), np.ones(5), E, np.zeros((0, 4)), -1, 1)
    with pytest.raises(ValueError):
        obj.value([1, 1])


def test_centering_widens_similarity_for_relu_like_features():
    raw = random_instance(0, n=40, center=False, nonneg=True)
    cen = random_instance(0, n=40, center=True, nonneg=True)
    off = ~np.eye(40, dtype=bool)
    assert raw.sim[off].min() >= 0.5                     # non-negative features: raw sim never below 0.5
    assert cen.sim[off].min() < raw.sim[off].min()       # centring uses more of [0, 1]
    assert cen.sim.min() >= 0 and cen.sim.max() <= 1
    assert np.allclose(np.linalg.norm(cen.emb, axis=1), 1, atol=1e-5)


def test_centering_does_not_change_uncertainty_or_weights():
    a = random_instance(5, n=20, center=False)
    b = random_instance(5, n=20, center=True)
    assert np.array_equal(a.U, b.U) and np.array_equal(a.w, b.w)


def test_from_scores():
    rng = make_rng(0)
    scores = {"U": rng.random(6), "w": rng.random(6), "emb_pool": unit_rows(rng, 6, 4),
              "emb_labeled": unit_rows(rng, 2, 4)}
    assert from_scores(scores, 0.1, 1.0).n == 6


# ------------------------------------------------ naive greedy
def greedy_reference(obj, budget):
    """Slow greedy straight from the definition: argmax of f(S ∪ {x}) - f(S), recomputed from scratch."""
    S = []
    for _ in range(budget):
        best = max((x for x in range(obj.n) if x not in S), key=lambda x: (obj.value(S + [x]) - obj.value(S), -x))
        S.append(best)
    return S


@pytest.mark.parametrize("case", range(15))
def test_naive_greedy_matches_definition(case):
    obj = random_instance(case, n=15)
    res = naive_greedy(obj, 5)
    ref = greedy_reference(obj, 5)
    # identical picks (barring exact float ties), and identical objective value
    assert obj.value(res.indices) == pytest.approx(obj.value(ref), abs=1e-5)
    assert res.value == pytest.approx(obj.value(res.indices), abs=1e-5)  # accumulated == from scratch


def test_naive_greedy_basic_properties():
    obj = random_instance(3, n=30)
    res = naive_greedy(obj, 10)
    assert len(res.indices) == 10 and len(np.unique(res.indices)) == 10
    assert res.indices.min() >= 0 and res.indices.max() < 30
    assert np.array_equal(res.indices, naive_greedy(obj, 10).indices)        # deterministic
    assert all(g1 >= g2 - 1e-6 for g1, g2 in zip(res.gains, res.gains[1:]))  # diminishing returns
    assert res.gain_evals == sum(30 - k for k in range(10))
    with pytest.raises(ValueError):
        naive_greedy(obj, 31)


@pytest.mark.parametrize("case", range(20))
def test_naive_greedy_meets_the_guarantee_on_small_instances(case):
    """Gain of greedy >= (1 - 1/e) x optimal gain (brute force over all subsets)."""
    obj = random_instance(case, n=10)
    budget = 3
    f0 = obj.empty_value()
    opt = max(obj.value(S) for S in itertools.combinations(range(obj.n), budget))
    res = naive_greedy(obj, budget)
    assert res.value - f0 >= (1 - 1 / math.e) * (opt - f0) - 1e-6


# ------------------------------------------------ alpha rule and the `full` entry point
from src.selection.greedy import equal_potential_alpha, resolve_alpha, select_full  # noqa: E402


def scores_dict(seed, n=30, d=8):
    rng = make_rng(seed)
    return {"U": rng.random(n), "w": rng.random(n), "emb_pool": unit_rows(rng, n, d),
            "emb_labeled": unit_rows(rng, 3, d)}


@pytest.mark.parametrize("seed", range(5))
def test_equal_potential_balances_the_two_terms(seed):
    s, B, beta = scores_dict(seed), 6, 1.0
    a = equal_potential_alpha(s["U"], s["w"], s["emb_pool"], s["emb_labeled"], beta, B)
    top_u = np.sort(s["U"])[::-1][:B].sum()
    cov_only = naive_greedy(Objective(s["U"], s["w"], s["emb_pool"], s["emb_labeled"], 0.0, beta), B)
    assert a * top_u == pytest.approx(beta * cov_only.gain)
    assert a > 0


def test_equal_potential_fallbacks():
    s, B = scores_dict(0), 5
    assert equal_potential_alpha(np.zeros(30), s["w"], s["emb_pool"], s["emb_labeled"], 1.0, B) == 1 / B
    assert equal_potential_alpha(s["U"], np.zeros(30), s["emb_pool"], s["emb_labeled"], 1.0, B) == 1 / B


def test_resolve_alpha_options():
    s, B = scores_dict(1), 5
    args = (s["U"], s["w"], s["emb_pool"], s["emb_labeled"], 1.0, B)
    assert resolve_alpha("inv_budget", *args) == 1 / B
    assert resolve_alpha(0.3, *args) == 0.3
    assert resolve_alpha("equal_potential", *args) == equal_potential_alpha(*args)


def test_select_full_returns_valid_picks_and_diagnostics():
    s = scores_dict(2)
    res, diag = select_full(s, 7)
    assert len(np.unique(res.indices)) == 7 and diag["alpha"] > 0
    assert 0 <= diag["coverage_share"] <= 1 and 0 <= diag["overlap_top_u"] <= 7
    assert diag["overlap_chance"] == pytest.approx(7 * 7 / 30)
    res2, diag2 = select_full(s, 7)
    assert np.array_equal(res.indices, res2.indices) and diag == diag2
    res_u, diag_u = select_full(s, 7, alpha=1.0, beta=0.0)   # beta = 0 -> pure uncertainty = top-k by U
    assert set(res_u.indices.tolist()) == set(np.argsort(-s["U"])[:7].tolist())
    assert diag_u["overlap_top_u"] == 7 and diag_u["coverage_share"] == pytest.approx(0, abs=1e-9)
    res_n, _ = select_full(s, 7, greedy="naive")
    assert np.array_equal(np.sort(res_n.indices), np.sort(res.indices))  # lazy == naive
