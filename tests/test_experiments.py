"""Module 7 tests: the experiment helpers compute what they claim (small, fast cases)."""
import math

import numpy as np
import pytest

from src import exp_approx, exp_runtime
from src.utils.seed import make_rng


def test_evaluate_instance_rows_and_ratios():
    data = exp_approx.synthetic_instance(14, make_rng(0))
    rows = exp_approx.evaluate_instance(0, "synthetic", 14, 3, data)
    by = {r["method"]: r for r in rows}
    assert set(by) == {"opt", "naive", "lazy", "stochastic", "random"}
    assert by["opt"]["ratio"] == 1.0 and by["opt"]["gain_evals"] == math.comb(14, 3)
    assert by["naive"]["ratio"] == pytest.approx(by["lazy"]["ratio"], abs=1e-6)
    assert by["naive"]["ratio"] >= 1 - 1 / math.e - 1e-9
    for r in rows:
        assert r["value"] <= by["opt"]["value"] + 1e-5   # nothing beats the optimum
    assert by["random"]["ratio"] < by["naive"]["ratio"]


def test_real_instance_subsets_scores():
    rng = make_rng(1)
    scores = {"U": rng.random(50), "w": rng.random(50),
              "emb_pool": rng.normal(size=(50, 8)).astype(np.float32),
              "emb_labeled": rng.normal(size=(3, 8)).astype(np.float32)}
    U, w, E, L = exp_approx.real_instance(scores, 20, make_rng(2))
    assert len(U) == len(w) == len(E) == 20 and len(L) == 3


def test_runtime_helpers(monkeypatch):
    monkeypatch.setattr(exp_runtime, "DIM", 16)
    monkeypatch.setattr(exp_runtime, "BUDGET", 5)
    rows = [exp_runtime.time_one(m, 200, 0) for m in exp_runtime.METHODS]
    assert all(r["time_s"] > 0 and r["gain_evals"] > 0 for r in rows)
    by = {r["method"]: r for r in rows}
    assert by["naive"]["value"] == pytest.approx(by["lazy"]["value"], abs=1e-6)
    assert by["lazy"]["gain_evals"] <= by["naive"]["gain_evals"]
    n = np.array([1e3, 2e3, 4e3])
    assert exp_runtime.fit_slope(n, 3 * n**2) == pytest.approx(2.0)
