"""Greedy maximisation of the objective under a cardinality constraint (BUILD_PLAN Modules 5-6).

Pure NumPy. Every variant returns a GreedyResult with indices into the candidate arrays.

A1 naive greedy (this module): each step evaluates the marginal gain of every remaining
   candidate (vectorised) and picks the best. O(B * N^2) time with the precomputed
   similarity matrix. Guarantee: f(S) - f(∅) >= (1 - 1/e) * (OPT - f(∅))
   (Nemhauser, Wolsey & Fisher, 1978).
A2 lazy greedy (Minoux 1978): same picks as A1, far fewer gain evaluations.
A3 stochastic greedy (Mirzasoleiman et al. 2015): random sample of R candidates per step,
   (1 - 1/e - eps) in expectation.

Ties are broken by the lowest index, so results are deterministic.

alpha: the plan's alpha = 1/B lets the uncertainty term swamp coverage (Module 5 finding),
so the default is the 'equal_potential' rule (see equal_potential_alpha). alpha is fixed
within a round, so f stays monotone submodular and the guarantee holds.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

import numpy as np

from src.selection.objective import Objective
from src.utils.seed import make_rng


@dataclass
class GreedyResult:
    indices: np.ndarray            # selected candidate indices, in pick order
    value: float                   # f(S), accumulated as f(∅) + sum of gains
    empty_value: float             # f(∅)
    gain_evals: int                # number of marginal-gain evaluations
    gains: list = field(default_factory=list)  # gain of each pick, in order

    @property
    def gain(self) -> float:
        """f(S) - f(∅): the quantity the (1 - 1/e) guarantee is stated on."""
        return self.value - self.empty_value


def _check_budget(n: int, budget: int) -> None:
    if not 0 < budget <= n:
        raise ValueError(f"budget must be in [1, {n}], got {budget}")


def naive_greedy(obj: Objective, budget: int) -> GreedyResult:
    """A1: evaluate every remaining candidate's gain at every step."""
    _check_budget(obj.n, budget)
    cur = obj.init_cur()
    remaining = np.ones(obj.n, dtype=bool)
    picked, gains, evals = [], [], 0
    for _ in range(budget):
        cand = np.flatnonzero(remaining)
        g = obj.gains(cur, cand)
        evals += len(cand)
        best = int(np.argmax(g))  # first maximum -> lowest index among ties
        x = int(cand[best])
        picked.append(x)
        gains.append(float(g[best]))
        remaining[x] = False
        cur = obj.update(cur, x)
    f0 = obj.empty_value()
    return GreedyResult(np.asarray(picked, dtype=np.int64), f0 + float(np.sum(gains)), f0, evals, gains)


def lazy_greedy(obj: Objective, budget: int) -> GreedyResult:
    """A2 (Minoux 1978): max-heap of stale upper bounds.

    By submodularity a candidate's gain can only shrink as S grows, so a gain computed at an
    earlier step is an upper bound. Pop the top; if its bound was computed at the current step
    it is exact and beats every other bound -> accept. Otherwise recompute it and push it back.
    Selects the same set as naive greedy (ties -> lowest index) with far fewer gain evaluations.
    """
    _check_budget(obj.n, budget)
    cur = obj.init_cur()
    initial = obj.gains(cur)  # one vectorised pass: exact gains for S = ∅
    evals = obj.n
    # heap entries: (-upper bound, index, step at which the bound was computed)
    heap = [(-float(g), i, 0) for i, g in enumerate(initial)]
    heapq.heapify(heap)
    picked, gains = [], []
    for step in range(budget):
        while True:
            neg_ub, x, computed_at = heapq.heappop(heap)
            if computed_at == step:  # fresh: exact gain, and >= every other (stale) upper bound
                picked.append(x)
                gains.append(-neg_ub)
                cur = obj.update(cur, x)
                break
            g = obj.gain(cur, x)
            evals += 1
            heapq.heappush(heap, (-g, x, step))
    f0 = obj.empty_value()
    return GreedyResult(np.asarray(picked, dtype=np.int64), f0 + float(np.sum(gains)), f0, evals, gains)


def stochastic_sample_size(n: int, budget: int, eps: float) -> int:
    """R = ceil((N / B) * ln(1 / eps)) (Mirzasoleiman et al. 2015)."""
    return max(1, math.ceil(n / budget * math.log(1.0 / eps)))


def stochastic_greedy(obj: Objective, budget: int, eps: float = 0.1,
                      seed: int | np.random.Generator = 0) -> GreedyResult:
    """A3: each step, evaluate a random sample of R remaining candidates and pick the best.

    Guarantee (1 - 1/e - eps) in expectation, with O(N ln(1/eps)) gain evaluations in total.
    """
    _check_budget(obj.n, budget)
    if not 0 < eps < 1:
        raise ValueError("eps must be in (0, 1)")
    rng = make_rng(seed)
    R = stochastic_sample_size(obj.n, budget, eps)
    cur = obj.init_cur()
    remaining = np.ones(obj.n, dtype=bool)
    picked, gains, evals = [], [], 0
    for _ in range(budget):
        pool = np.flatnonzero(remaining)
        sample = np.sort(rng.choice(pool, size=min(R, len(pool)), replace=False))
        g = obj.gains(cur, sample)
        evals += len(sample)
        best = int(np.argmax(g))
        x = int(sample[best])
        picked.append(x)
        gains.append(float(g[best]))
        remaining[x] = False
        cur = obj.update(cur, x)
    f0 = obj.empty_value()
    return GreedyResult(np.asarray(picked, dtype=np.int64), f0 + float(np.sum(gains)), f0, evals, gains)


def run_greedy(name: str, obj: Objective, budget: int, eps: float = 0.1, seed=0) -> GreedyResult:
    if name == "naive":
        return naive_greedy(obj, budget)
    if name == "lazy":
        return lazy_greedy(obj, budget)
    if name == "stochastic":
        return stochastic_greedy(obj, budget, eps, seed)
    raise ValueError(f"unknown greedy variant {name!r}")


# ---------------------------------------------------------------- choosing alpha
def equal_potential_alpha(U, w, emb, emb_labeled, beta: float, budget: int, center: bool = True) -> float:
    """alpha such that the two terms have the same potential this round:

        alpha * (sum of the B largest U)  =  beta * (gain of coverage-only greedy with B picks)

    i.e. the best total the uncertainty term alone could reach equals what the coverage term
    alone reaches. Uses no labels and no test results; computed from the round's scores only.
    Coverage-only greedy runs with lazy greedy (deterministic, identical to naive).
    Falls back to 1/B if either potential is zero (degenerate rounds).
    """
    U = np.asarray(U, dtype=np.float64)
    top_u = float(np.sort(U)[::-1][:budget].sum())
    cov_only = lazy_greedy(Objective(U, w, emb, emb_labeled, 0.0, beta, center=center), budget)
    if top_u <= 0 or cov_only.gain <= 0:
        return 1.0 / budget
    return float(cov_only.gain / top_u)


def resolve_alpha(alpha, U, w, emb, emb_labeled, beta: float, budget: int, center: bool = True) -> float:
    """alpha from the config: a number, 'inv_budget' (= 1/B, the original plan) or 'equal_potential'."""
    if alpha == "equal_potential":
        return equal_potential_alpha(U, w, emb, emb_labeled, beta, budget, center)
    if alpha == "inv_budget":
        return 1.0 / budget
    return float(alpha)


def select_full(scores: dict, budget: int, alpha="equal_potential", beta: float = 1.0, center: bool = True,
                greedy: str = "lazy", eps: float = 0.1, seed=0) -> tuple[GreedyResult, dict]:
    """The `full` strategy: greedy on f with the round's alpha.

    Returns (result, diagnostics). Diagnostics are saved with each round's selection so the
    balance of the two terms can be checked on real data (Module 5 decision):
      alpha, coverage_share (fraction of the gain from the coverage term),
      overlap_top_u (picks shared with top-B by uncertainty), overlap_chance (expected by chance).
    """
    U, w, E, L = scores["U"], scores["w"], scores["emb_pool"], scores["emb_labeled"]
    a = resolve_alpha(alpha, U, w, E, L, beta, budget, center)
    obj = Objective(U, w, E, L, a, beta, center=center)
    res = run_greedy(greedy, obj, budget, eps, seed)
    u_part = a * float(np.asarray(U, dtype=np.float64)[res.indices].sum())
    top_u = set(np.argsort(-np.asarray(U), kind="stable")[:budget].tolist())
    diag = {
        "alpha": a,
        "beta": float(beta),
        "greedy": greedy,
        "f_empty": res.empty_value,
        "f_selected": res.value,
        "coverage_share": (res.gain - u_part) / res.gain if res.gain > 0 else 0.0,
        "overlap_top_u": len(top_u & set(res.indices.tolist())),
        "overlap_chance": budget * budget / len(U),
    }
    return res, diag
