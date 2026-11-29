"""Module 6 tests (BUILD_PLAN §7.5): lazy == naive, approximation guarantees vs brute force,
stochastic greedy in expectation, evaluation counts, determinism."""
import itertools
import math

import numpy as np
import pytest

from src.selection.exact import brute_force_opt
from src.selection.greedy import (lazy_greedy, naive_greedy, run_greedy, stochastic_greedy,
                                  stochastic_sample_size)
from src.selection.objective import Objective
from src.utils.seed import make_rng

BOUND = 1 - 1 / math.e
EPS = 0.1


def unit_rows(rng, n, d):
    x = rng.normal(size=(n, d)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def instance(seed, n, d=8, n_lab=2, alpha=None, center=True, precompute=True):
    rng = make_rng(seed)
    return Objective(rng.random(n), rng.random(n), unit_rows(rng, n, d), unit_rows(rng, n_lab, d),
                     alpha=float(rng.uniform(0, 0.3)) if alpha is None else alpha, beta=1.0,
                     center=center, precompute=precompute)


def approx_ratio(obj, value, opt):
    f0 = obj.empty_value()
    return (value - f0) / (opt - f0) if opt - f0 > 1e-12 else 1.0


SMALL = [(n, b, seed) for n in (20, 30, 40) for b in (3, 4, 5) for seed in range(2)]


# ------------------------------------------------ lazy greedy
@pytest.mark.parametrize("seed", range(20))
def test_lazy_equals_naive_objective_value(seed):
    obj = instance(seed, n=int(make_rng(seed).integers(20, 120)))
    B = int(make_rng(seed + 1).integers(1, 20))
    a, b = naive_greedy(obj, B), lazy_greedy(obj, B)
    assert abs(a.value - b.value) <= 1e-6
    assert abs(obj.value(a.indices) - obj.value(b.indices)) <= 1e-6
    assert b.gain_evals <= a.gain_evals


def test_lazy_uses_far_fewer_evaluations_on_a_larger_instance():
    obj = instance(0, n=1000, d=16)
    a, b = naive_greedy(obj, 50), lazy_greedy(obj, 50)
    assert abs(a.value - b.value) <= 1e-6
    assert b.gain_evals < a.gain_evals / 5


def test_lazy_on_demand_matches_precomputed():
    a = lazy_greedy(instance(3, n=200, precompute=True), 15)
    b = lazy_greedy(instance(3, n=200, precompute=False), 15)
    assert abs(a.value - b.value) <= 1e-6


# ------------------------------------------------ exact optimum
def test_brute_force_matches_itertools_reference():
    obj = instance(0, n=12)
    best, opt = brute_force_opt(obj, 3, chunk=50)
    ref = max(obj.value(S) for S in itertools.combinations(range(12), 3))
    assert opt == pytest.approx(ref, abs=1e-5)
    assert obj.value(best) == pytest.approx(opt, abs=1e-5)


def test_brute_force_refuses_huge_instances():
    with pytest.raises(ValueError):
        brute_force_opt(instance(0, n=100, precompute=True), 10)


@pytest.mark.parametrize("n,budget,seed", SMALL)
def test_greedy_meets_one_minus_one_over_e(n, budget, seed):
    obj = instance(seed, n)
    _, opt = brute_force_opt(obj, budget)
    for res in (naive_greedy(obj, budget), lazy_greedy(obj, budget)):
        assert approx_ratio(obj, res.value, opt) >= BOUND - 1e-6
        assert res.value <= opt + 1e-5  # never above the optimum


@pytest.mark.parametrize("n,budget,seed", SMALL)
def test_stochastic_meets_its_bound_on_average(n, budget, seed):
    obj = instance(seed, n)
    _, opt = brute_force_opt(obj, budget)
    ratios = [approx_ratio(obj, stochastic_greedy(obj, budget, EPS, run).value, opt) for run in range(20)]
    assert np.mean(ratios) >= BOUND - EPS - 1e-6


# ------------------------------------------------ stochastic greedy details
def test_stochastic_sample_size_and_evaluations():
    assert stochastic_sample_size(1000, 100, 0.1) == math.ceil(10 * math.log(10))
    obj = instance(1, n=500)
    res = stochastic_greedy(obj, 20, 0.1, seed=0)
    R = stochastic_sample_size(500, 20, 0.1)
    assert res.gain_evals <= 20 * R
    assert res.gain_evals < naive_greedy(obj, 20).gain_evals


def test_stochastic_seeded():
    obj = instance(2, n=300)
    a, b = stochastic_greedy(obj, 10, 0.1, seed=5), stochastic_greedy(obj, 10, 0.1, seed=5)
    c = stochastic_greedy(obj, 10, 0.1, seed=6)
    assert np.array_equal(a.indices, b.indices)
    assert not np.array_equal(a.indices, c.indices)
    with pytest.raises(ValueError):
        stochastic_greedy(obj, 10, 1.5)


# ------------------------------------------------ shared contract
@pytest.mark.parametrize("name", ["naive", "lazy", "stochastic"])
@pytest.mark.parametrize("budget", [1, 7, 60])
def test_all_variants_return_valid_deterministic_picks(name, budget):
    obj = instance(4, n=60)
    a, b = run_greedy(name, obj, budget, EPS, seed=1), run_greedy(name, obj, budget, EPS, seed=1)
    assert len(a.indices) == budget == len(np.unique(a.indices))
    assert a.indices.min() >= 0 and a.indices.max() < 60
    assert np.array_equal(a.indices, b.indices)
    assert a.value == pytest.approx(obj.value(a.indices), abs=1e-5)


def test_unknown_variant_and_bad_budget():
    obj = instance(0, n=10)
    with pytest.raises(ValueError):
        run_greedy("fast", obj, 3)
    for fn in (naive_greedy, lazy_greedy):
        with pytest.raises(ValueError):
            fn(obj, 0)
