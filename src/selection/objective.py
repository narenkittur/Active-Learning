"""Facility-location objective with a modular uncertainty term (BUILD_PLAN Module 5).

Pure NumPy: arrays in, numbers / index arrays out.

Given the candidate pool V (|V| = N), the labelled set L and a chosen set S ⊆ V:

    f(S) = alpha * sum_{x in S} U(x)  +  beta * F(S)

    F(S) = (1 / W) * sum_{y in V} w(y) * max_{s in S ∪ L} sim(y, s),   W = sum_y w(y)
           (max over the empty set := 0; if W = 0 the coverage term is 0)

    sim(y, s) = (1 + cos(e'_y, e'_s)) / 2   in [0, 1]   (must be non-negative)

    e' = normalise(e - mu), mu = mean embedding of the candidate pool (center=True, default).
    Centring matters: ResNet features follow a ReLU, so raw cosines are all >= 0 and the
    similarity would only span ~[0.73, 0.97], leaving the coverage term almost flat
    (Module 5 finding in plan/BUILD_PLAN.md). Centring uses no labels and keeps sim in [0, 1].

Monotone and submodular (U >= 0, w >= 0, sim >= 0), so greedy gets
f(S) - f(∅) >= (1 - 1/e) * (OPT - f(∅)).   Note f(∅) = beta * F(L) because coverage
is conditional on what is already labelled.

Incremental form used by every greedy variant:
    cur[y]  = max_{s in S ∪ L} sim(y, s)                    (starts from L)
    gain(x) = alpha*U(x) + (beta/W) * sum_y w(y) * max(0, sim(y, x) - cur[y])
    after picking x:  cur = max(cur, sim(:, x))
"""
from __future__ import annotations

import numpy as np

CHUNK = 512  # candidates per block when computing many gains at once (bounds memory to N x CHUNK)


def similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(1 + cos) / 2 between rows of a and rows of b (rows assumed L2-normalised). In [0, 1]."""
    s = (1.0 + np.asarray(a, dtype=np.float32) @ np.asarray(b, dtype=np.float32).T) / 2.0
    return np.clip(s, 0.0, 1.0)


def center_embeddings(emb: np.ndarray, emb_labeled: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Subtract the candidate-pool mean from both sets and re-normalise rows to unit length."""
    emb = np.asarray(emb, dtype=np.float32)
    mu = emb.mean(axis=0, keepdims=True)

    def renorm(x):
        x = np.asarray(x, dtype=np.float32).reshape(-1, emb.shape[1]) - mu
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

    return renorm(emb), renorm(emb_labeled)


class Objective:
    """f(S) for one selection round.

    Args:
        U: uncertainty per candidate, [N], >= 0.
        w: instability weight per candidate, [N], >= 0.
        emb: L2-normalised candidate embeddings, [N, d].
        emb_labeled: L2-normalised embeddings of the labelled set, [M, d] (M may be 0).
        alpha, beta: non-negative weights.
        precompute: build the N x N similarity matrix (fast, O(N^2) memory). If False,
            similarity columns are computed on demand (for large N).
        center: centre embeddings on the candidate-pool mean before computing similarity.
    """

    def __init__(self, U, w, emb, emb_labeled, alpha: float, beta: float, precompute: bool = True,
                 center: bool = True):
        self.U = np.asarray(U, dtype=np.float64).ravel()
        self.w = np.asarray(w, dtype=np.float64).ravel()
        self.emb = np.ascontiguousarray(emb, dtype=np.float32)
        self.n = len(self.U)
        if len(self.w) != self.n or len(self.emb) != self.n:
            raise ValueError("U, w and emb must have the same length")
        if (self.U < 0).any() or (self.w < 0).any():
            raise ValueError("U and w must be non-negative")
        if alpha < 0 or beta < 0:
            raise ValueError("alpha and beta must be non-negative")
        self.alpha, self.beta = float(alpha), float(beta)
        self.W = float(self.w.sum())
        self.coef = self.beta / self.W if self.W > 0 else 0.0  # weight of the coverage sum
        L = np.asarray(emb_labeled, dtype=np.float32).reshape(-1, self.emb.shape[1])
        self.center = bool(center)
        if self.center:
            self.emb, L = center_embeddings(self.emb, L)
        self._cur0 = np.zeros(self.n, dtype=np.float64)
        for start in range(0, len(L), 4096):  # nearest labelled point, in blocks
            self._cur0 = np.maximum(self._cur0, similarity(self.emb, L[start:start + 4096]).max(axis=1))
        self.sim = similarity(self.emb, self.emb) if precompute else None

    # ------------------------------------------------------------ similarity columns
    def sim_cols(self, idx) -> np.ndarray:
        """sim(:, idx) as an [N, len(idx)] array (from the matrix, or computed on demand)."""
        idx = np.atleast_1d(np.asarray(idx, dtype=np.int64))
        if self.sim is not None:
            return self.sim[:, idx]
        return similarity(self.emb, self.emb[idx])

    # ------------------------------------------------------------ incremental interface
    def init_cur(self) -> np.ndarray:
        """Coverage of each candidate by the labelled set alone (the state for S = ∅)."""
        return self._cur0.copy()

    def gains(self, cur: np.ndarray, candidates=None) -> np.ndarray:
        """Marginal gains f(S ∪ {x}) - f(S) for each x in `candidates` (default: all), given cur."""
        cand = np.arange(self.n) if candidates is None else np.asarray(candidates, dtype=np.int64)
        out = self.alpha * self.U[cand]
        if self.coef == 0.0 or len(cand) == 0:
            return out
        cov = np.empty(len(cand), dtype=np.float64)
        cur32 = cur.astype(np.float32)[:, None]
        for start in range(0, len(cand), CHUNK):
            block = self.sim_cols(cand[start:start + CHUNK])          # [N, k]
            cov[start:start + CHUNK] = self.w @ np.maximum(block - cur32, 0.0)
        return out + self.coef * cov

    def gain(self, cur: np.ndarray, x: int) -> float:
        return float(self.gains(cur, [x])[0])

    def update(self, cur: np.ndarray, x: int) -> np.ndarray:
        """Coverage after adding x: cur = max(cur, sim(:, x))."""
        return np.maximum(cur, self.sim_cols([x])[:, 0])

    # ------------------------------------------------------------ from-scratch evaluation
    def coverage(self, cur: np.ndarray) -> float:
        """F for a coverage vector: (1/W) * sum_y w(y) * cur[y]."""
        return float(self.w @ cur) / self.W if self.W > 0 else 0.0

    def value(self, S) -> float:
        """f(S) computed from scratch (independent of the incremental path)."""
        S = np.asarray(list(S), dtype=np.int64)
        if len(np.unique(S)) != len(S):
            raise ValueError("S must not contain duplicates")
        cur = self._cur0
        if len(S):
            cur = np.maximum(cur, similarity(self.emb, self.emb[S]).max(axis=1))
        return self.alpha * float(self.U[S].sum()) + self.beta * self.coverage(cur)

    def empty_value(self) -> float:
        """f(∅) = beta * F(L)."""
        return self.beta * self.coverage(self._cur0)


def from_scores(scores: dict, alpha: float, beta: float, precompute: bool = True, center: bool = True) -> Objective:
    """Build the objective from a Module 3 scores dict (keys U, w, emb_pool, emb_labeled)."""
    return Objective(scores["U"], scores["w"], scores["emb_pool"], scores["emb_labeled"], alpha, beta,
                     precompute, center)
