"""Baseline selectors (BUILD_PLAN Module 4). Pure NumPy: arrays in, indices out.

All selectors return B unique indices into the CANDIDATE arrays they were given
(0 .. N-1); the caller maps them back to pool positions.

A7 random            uniform without replacement, seeded                      O(B)
A6 top-k             top-B by a score (uncertainty U, or instability w)        O(N log N)
A5 k-center greedy   core-set (Sener & Savarese 2018; Gonzalez 1985):          O(B * N * d)
                     repeatedly pick the candidate farthest (cosine distance)
                     from everything already labelled or picked.
"""
from __future__ import annotations

import numpy as np

from src.utils.seed import make_rng


def _check_budget(n: int, budget: int) -> None:
    if not 0 < budget <= n:
        raise ValueError(f"budget must be in [1, {n}], got {budget}")


def random_select(n: int, budget: int, seed: int | np.random.Generator) -> np.ndarray:
    """B indices drawn uniformly without replacement from range(n)."""
    _check_budget(n, budget)
    return np.sort(make_rng(seed).choice(n, size=budget, replace=False)).astype(np.int64)


def topk_select(scores: np.ndarray, budget: int) -> np.ndarray:
    """Indices of the B highest scores, in decreasing order. Ties go to the lower index."""
    scores = np.asarray(scores, dtype=np.float64).ravel()
    _check_budget(len(scores), budget)
    order = np.argsort(-scores, kind="stable")
    return order[:budget].astype(np.int64)


def coreset_select(emb_candidates: np.ndarray, emb_labeled: np.ndarray, budget: int) -> np.ndarray:
    """k-center greedy on L2-normalised embeddings, cosine distance d = 1 - cos.

    Keeps min_dist[y] = distance from candidate y to its nearest labelled-or-picked point;
    each step picks argmax(min_dist) (ties -> lower index), then updates min_dist.
    With an empty labelled set the first pick is index 0 (all distances are +inf).
    """
    E = np.asarray(emb_candidates, dtype=np.float32)
    n = len(E)
    _check_budget(n, budget)
    L = np.asarray(emb_labeled, dtype=np.float32).reshape(-1, E.shape[1])
    if len(L):
        # nearest labelled point for every candidate, computed in blocks to bound memory
        min_dist = np.empty(n, dtype=np.float64)
        for start in range(0, n, 4096):
            block = E[start:start + 4096] @ L.T
            min_dist[start:start + 4096] = 1.0 - block.max(axis=1)
    else:
        min_dist = np.full(n, np.inf)
    picked = np.empty(budget, dtype=np.int64)
    chosen = np.zeros(n, dtype=bool)
    for k in range(budget):
        dist = np.where(chosen, -np.inf, min_dist)
        x = int(np.argmax(dist))
        picked[k] = x
        chosen[x] = True
        min_dist = np.minimum(min_dist, 1.0 - E @ E[x])
    return picked
