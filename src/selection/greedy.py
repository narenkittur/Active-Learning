"""Greedy maximisation of the objective under a cardinality constraint (BUILD_PLAN Modules 5-6).

Pure NumPy. Every variant returns a GreedyResult with indices into the candidate arrays.

A1 naive greedy (this module): each step evaluates the marginal gain of every remaining
   candidate (vectorised) and picks the best. O(B * N^2) time with the precomputed
   similarity matrix. Guarantee: f(S) - f(∅) >= (1 - 1/e) * (OPT - f(∅))
   (Nemhauser, Wolsey & Fisher, 1978).
A2 lazy greedy and A3 stochastic greedy are added in Module 6.

Ties are broken by the lowest index, so results are deterministic.

alpha: the plan's alpha = 1/B lets the uncertainty term swamp coverage (Module 5 finding),
so the default is the 'equal_potential' rule (see equal_potential_alpha). alpha is fixed
within a round, so f stays monotone submodular and the guarantee holds.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.selection.objective import Objective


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


GREEDY = {"naive": naive_greedy}  # Module 6 adds "lazy" and "stochastic"


# ---------------------------------------------------------------- choosing alpha
def equal_potential_alpha(U, w, emb, emb_labeled, beta: float, budget: int, center: bool = True,
                          greedy: str = "naive") -> float:
    """alpha such that the two terms have the same potential this round:

        alpha * (sum of the B largest U)  =  beta * (gain of coverage-only greedy with B picks)

    i.e. the best total the uncertainty term alone could reach equals what the coverage term
    alone reaches. Uses no labels and no test results; computed from the round's scores only.
    Falls back to 1/B if either potential is zero (degenerate rounds).
    """
    U = np.asarray(U, dtype=np.float64)
    top_u = float(np.sort(U)[::-1][:budget].sum())
    cov_only = GREEDY[greedy](Objective(U, w, emb, emb_labeled, 0.0, beta, center=center), budget)
    if top_u <= 0 or cov_only.gain <= 0:
        return 1.0 / budget
    return float(cov_only.gain / top_u)


def resolve_alpha(alpha, U, w, emb, emb_labeled, beta: float, budget: int, center: bool = True,
                  greedy: str = "naive") -> float:
    """alpha from the config: a number, 'inv_budget' (= 1/B, the original plan) or 'equal_potential'."""
    if alpha == "equal_potential":
        return equal_potential_alpha(U, w, emb, emb_labeled, beta, budget, center, greedy)
    if alpha == "inv_budget":
        return 1.0 / budget
    return float(alpha)


def select_full(scores: dict, budget: int, alpha="equal_potential", beta: float = 1.0, center: bool = True,
                greedy: str = "naive") -> tuple[GreedyResult, float]:
    """The `full` strategy: greedy on f with the round's alpha. Returns (result, alpha used)."""
    U, w, E, L = scores["U"], scores["w"], scores["emb_pool"], scores["emb_labeled"]
    a = resolve_alpha(alpha, U, w, E, L, beta, budget, center, greedy)
    obj = Objective(U, w, E, L, a, beta, center=center)
    return GREEDY[greedy](obj, budget), a
