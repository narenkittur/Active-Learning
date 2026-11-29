"""A4: exact optimum by brute force over all C(N, B) subsets (BUILD_PLAN Module 6).

Small instances only (N <= ~40, B <= ~5): C(40, 5) = 658,008 subsets, evaluated in
vectorised chunks. Used to measure greedy's empirical approximation ratio
    (f(S_greedy) - f(∅)) / (OPT - f(∅))
against the theoretical (1 - 1/e) bound. Pure NumPy.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from src.selection.objective import Objective

MAX_SUBSETS = 5_000_000


def _combination_chunks(n: int, budget: int, chunk: int):
    it = itertools.combinations(range(n), budget)
    while True:
        block = list(itertools.islice(it, chunk))
        if not block:
            return
        yield np.asarray(block, dtype=np.int64)


def brute_force_opt(obj: Objective, budget: int, chunk: int = 20_000) -> tuple[np.ndarray, float]:
    """Return (best subset, OPT) over all subsets of size `budget`. Ties -> lexicographically first."""
    if not 0 < budget <= obj.n:
        raise ValueError(f"budget must be in [1, {obj.n}], got {budget}")
    if math.comb(obj.n, budget) > MAX_SUBSETS:
        raise ValueError(f"C({obj.n}, {budget}) = {math.comb(obj.n, budget):,} subsets is too many for brute force")
    sim = obj.sim if obj.sim is not None else obj.sim_cols(np.arange(obj.n))
    cur0 = obj.init_cur().astype(np.float32)
    best_val, best_set = -np.inf, None
    for C in _combination_chunks(obj.n, budget, chunk):                   # C: [k, B]
        values = obj.alpha * obj.U[C].sum(axis=1)
        if obj.coef > 0:
            cover = sim[:, C].max(axis=2)                                  # [N, k]: best pick in each subset
            values = values + obj.coef * (obj.w @ np.maximum(cover, cur0[:, None]))
        i = int(np.argmax(values))
        if values[i] > best_val:
            best_val, best_set = float(values[i]), C[i].copy()
    return best_set, best_val
