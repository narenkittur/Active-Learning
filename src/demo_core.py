"""Logic behind the live demo (BUILD_PLAN Module 12). No Streamlit here, so it is testable.

Everything works from files Colab already saved; nothing is trained:
    results/scores/full_s{seed}_r{round}.npz    U, w, embeddings of every candidate
    results/selected/{strategy}_s{seed}_r{round}.json   what each strategy picked on Colab
    data/images.npy, data/splits.json, data/manifest.json

Round 0 is the default: every strategy starts from the same round-0 model, so their picks are
directly comparable. Selection reuses src/selection unchanged. Class names come only through
the oracle and are for display (selection never sees them). Every random choice takes an
explicit seed.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.selection.baselines import coreset_select, random_select, topk_select
from src.selection.exact import brute_force_opt
from src.selection.greedy import (equal_potential_alpha, lazy_greedy, naive_greedy,
                                  stochastic_greedy)
from src.selection.objective import Objective
from src.utils.seed import derive_seed, make_rng

DEMO_STRATEGIES = ["random", "uncertainty", "instability_topk", "coreset", "full"]
RACE_METHODS = ["naive", "lazy", "stochastic"]
CORRUPTION_TYPES = ["clean", "brightness", "blur", "occlusion"]
BOUND = 1 - 1 / math.e
BETA, EPS = 1.0, 0.1
SHORT_CLASS = {"Spider_mites Two-spotted_spider_mite": "Spider mites",
               "Tomato_Yellow_Leaf_Curl_Virus": "Yellow leaf curl", "Tomato_mosaic_virus": "Mosaic virus"}
TSNE_KEY, SAMPLE_KEY, GUARANTEE_KEY = 31, 555, 777  # seed namespaces for the demo's random choices


# ---------------------------------------------------------------- discovery and loading
def available_seeds(results_dir: Path, round_: int = 0) -> list[int]:
    """Seeds that have saved round scores for `full` (the demo instance)."""
    out = []
    for p in (Path(results_dir) / "scores").glob(f"full_s*_r{round_}.npz"):
        try:
            out.append(int(p.stem.split("_s")[1].split("_r")[0]))
        except ValueError:
            continue
    return sorted(out)


@dataclass
class Instance:
    """One selection round as Colab saw it: the candidates and their scores."""
    seed: int
    round: int
    budget: int
    pool_positions: np.ndarray      # candidate -> pool position
    U: np.ndarray
    w: np.ndarray
    emb: np.ndarray                 # candidate embeddings (L2-normalised)
    emb_labeled: np.ndarray
    ctype: np.ndarray               # corruption type of each candidate (from the manifest, not a label)
    severity: np.ndarray            # 0 for clean
    alpha_default: float            # equal-potential alpha for this round
    saved: dict = field(default_factory=dict)  # strategy -> candidate indices picked on Colab

    @property
    def n(self) -> int:
        return len(self.U)


def load_instance(results_dir: Path, data_dir: Path, seed: int, round_: int = 0, budget: int = 100) -> Instance:
    results_dir, data_dir = Path(results_dir), Path(data_dir)
    path = results_dir / "scores" / f"full_s{seed}_r{round_}.npz"
    with np.load(path) as z:
        sc = {k: z[k] for k in z.files}
    pos = np.asarray(sc["pool_positions"], dtype=np.int64)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))["pool"]
    specs = [manifest[p] for p in pos]
    saved = {}
    for s in DEMO_STRATEGIES:
        f = results_dir / "selected" / f"{s}_s{seed}_r{round_}.json"
        if f.exists():
            picked = np.asarray(json.loads(f.read_text(encoding="utf-8"))["pool_positions"], dtype=np.int64)
            idx = np.searchsorted(pos, picked)
            if np.all(idx < len(pos)) and np.array_equal(pos[np.minimum(idx, len(pos) - 1)], picked):
                saved[s] = idx
    U, w = sc["U"].astype(np.float64), sc["w"].astype(np.float64)
    E, L = sc["emb_pool"], sc["emb_labeled"]
    return Instance(seed=seed, round=round_, budget=budget, pool_positions=pos, U=U, w=w, emb=E, emb_labeled=L,
                    ctype=np.array([s["type"] for s in specs]),
                    severity=np.array([int(s.get("severity", 0)) for s in specs]),
                    alpha_default=equal_potential_alpha(U, w, E, L, BETA, budget, center=True), saved=saved)


class PoolImages:
    """Pool images as the model saw them (corruption applied on load), plus display class names."""

    def __init__(self, data_dir: Path):
        from src.data.datasets import load_images
        self.data_dir = Path(data_dir)
        self.images = load_images(self.data_dir)  # memory-mapped
        splits = json.loads((self.data_dir / "splits.json").read_text(encoding="utf-8"))
        self.pool_rows = np.asarray(splits["pool"], dtype=np.int64)
        self.specs = json.loads((self.data_dir / "manifest.json").read_text(encoding="utf-8"))["pool"]
        self.classes = [SHORT_CLASS.get(c.split("___")[-1], c.split("___")[-1].replace("_", " "))
                        for c in splits["classes"]]

    def image(self, pool_position: int) -> np.ndarray:
        from src.data.corruptions import apply
        p = int(pool_position)
        return apply(self.images[self.pool_rows[p]], self.specs[p])

    def tag(self, pool_position: int) -> str:
        sp = self.specs[int(pool_position)]
        return "clean" if sp["type"] == "clean" else f"{sp['type']} sev {sp['severity']}"

    def display_classes(self, pool_positions) -> list[str]:
        """Class names for display only, read through the oracle (selection never uses them)."""
        from src.data.oracle import Oracle
        labels = Oracle.from_data_dir(self.data_dir).reveal(np.asarray(pool_positions, dtype=np.int64))
        return [self.classes[int(c)] for c in labels]


# ---------------------------------------------------------------- screen 1: corruptions
SHOWCASE_SEVERITIES = (1, 2, 3, 4)


def _brightness_seed(darken: bool, start: int) -> int:
    """First seed >= start whose rng makes brightness() darken (or brighten)."""
    s = start
    while (make_rng(s).random() < 0.5) != darken:
        s += 1
    return s


def corruption_showcase(img: np.ndarray, seed: int = 0) -> list[tuple[str, list[tuple[str, np.ndarray]]]]:
    """Rows of (row name, [(column caption, image)]) showing every corruption next to the clean image.

    Probing types at severity 1-3 plus the held-out severity 4; then the held-out types (motion blur,
    Gaussian noise). Brightness is split into its darker and brighter halves so each row reads one way.
    Each row reuses one corruption seed, so e.g. the occlusion box keeps its place as it grows.
    """
    from src.data.corruptions import apply, make_spec
    base = derive_seed(seed, SAMPLE_KEY, 1)
    rows = []
    for name, ctype, s in (("Brightness (darker)", "brightness", _brightness_seed(True, base)),
                           ("Brightness (brighter)", "brightness", _brightness_seed(False, base)),
                           ("Blur", "blur", base), ("Occlusion", "occlusion", base)):
        cells = [("Clean", img)] + [(f"Severity {v}", apply(img, make_spec(ctype, v, s)))
                                    for v in SHOWCASE_SEVERITIES]
        rows.append((name, cells))
    rows.append(("Unseen types", [("Clean", img), ("Motion blur", apply(img, make_spec("motion", 1, base))),
                                  ("Gaussian noise", apply(img, make_spec("noise", 1, base)))]))
    return rows


def clean_leaf(inst: Instance, seed: int, pick: int = 0) -> int:
    """Pool position of a clean candidate for the showcase; `pick` is the button's counter."""
    clean = inst.pool_positions[inst.ctype == "clean"]
    return int(clean[make_rng(derive_seed(seed, SAMPLE_KEY, 2, pick)).integers(len(clean))])


# ---------------------------------------------------------------- screen 1: sample
def sample_positions(inst: Instance, k: int, seed: int, shuffle: int = 0) -> np.ndarray:
    """k candidate indices for the pool preview; `shuffle` is the button's counter."""
    rng = make_rng(derive_seed(seed, SAMPLE_KEY, shuffle))
    return np.sort(rng.choice(inst.n, size=min(k, inst.n), replace=False))


def corruption_counts(inst: Instance) -> dict[str, int]:
    return {t: int((inst.ctype == t).sum()) for t in CORRUPTION_TYPES}


def top_k(values: np.ndarray, k: int) -> np.ndarray:
    return topk_select(values, k)


# ---------------------------------------------------------------- screen 3: picks and the objective
def objective(inst: Instance, alpha: float, precompute: bool = False) -> Objective:
    return Objective(inst.U, inst.w, inst.emb, inst.emb_labeled, alpha, BETA, precompute=precompute, center=True)


def pick(inst: Instance, strategy: str, alpha: float | None = None) -> np.ndarray:
    """Candidate indices chosen by a strategy, exactly as the AL loop does it.

    `random` uses the loop's selection seed derive_seed(seed, round, 1), so it reproduces Colab.
    `full` runs lazy greedy at `alpha` (default: the round's equal-potential alpha).
    """
    B = inst.budget
    if strategy == "random":
        return random_select(inst.n, B, derive_seed(inst.seed, inst.round, 1))
    if strategy == "uncertainty":
        return topk_select(inst.U, B)
    if strategy == "instability_topk":
        return topk_select(inst.w, B)
    if strategy == "coreset":
        return coreset_select(inst.emb, inst.emb_labeled, B)
    if strategy == "full":
        a = inst.alpha_default if alpha is None else float(alpha)
        return lazy_greedy(objective(inst, a), B).indices
    raise ValueError(f"unknown demo strategy {strategy!r}")


def describe(inst: Instance, picks: dict[str, np.ndarray], alpha: float) -> list[dict]:
    """Per strategy: coverage F(S ∪ L), its gain over F(L), sum of U, f(S) at `alpha`, corrupted share."""
    cov = objective(inst, 0.0)  # alpha = 0, beta = 1: value(S) = F(S ∪ L)
    f_empty = cov.empty_value()
    top_u = set(topk_select(inst.U, inst.budget).tolist())
    rows = []
    for s, idx in picks.items():
        idx = np.asarray(idx, dtype=np.int64)
        F = cov.value(idx)
        su = float(inst.U[idx].sum())
        rows.append({"strategy": s, "coverage": F, "coverage_gain": F - f_empty, "sum_U": su,
                     "f": alpha * su + F, "f_gain": alpha * su + F - f_empty,
                     "corrupted": float(np.mean(inst.ctype[idx] != "clean")),
                     "overlap_top_u": len(top_u & set(idx.tolist()))})
    return rows


# ---------------------------------------------------------------- screen 3: the map
def tsne_coords(inst: Instance, cache_dir: Path, perplexity: float = 30.0) -> tuple[np.ndarray, np.ndarray]:
    """2-D t-SNE of [candidates; labelled] embeddings, cached as .npy (deterministic: fixed seed)."""
    cache_dir = Path(cache_dir)
    path = cache_dir / f"tsne_s{inst.seed}_r{inst.round}_n{inst.n}.npy"
    if path.exists():
        xy = np.load(path)
    else:
        from sklearn.manifold import TSNE
        X = np.concatenate([inst.emb, inst.emb_labeled]).astype(np.float64)
        X = X - X.mean(axis=0)
        X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
        k = min(50, X.shape[1], X.shape[0] - 1)  # PCA to 50 dims first (standard t-SNE practice)
        _, _, vt = np.linalg.svd(X, full_matrices=False)
        Z = X @ vt[:k].T
        perp = min(perplexity, (len(Z) - 1) / 3)
        xy = TSNE(n_components=2, perplexity=perp, init="pca", learning_rate="auto",
                  random_state=derive_seed(inst.seed, TSNE_KEY) % (2 ** 31)).fit_transform(Z)
        xy = xy.astype(np.float32)
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(path, xy)
    return xy[:inst.n], xy[inst.n:]


# ---------------------------------------------------------------- screen 4: speed race
def race_one(inst: Instance, method: str, alpha: float | None = None, seed: int = 0) -> dict:
    """Time one greedy variant on the whole candidate set (naive includes building the N x N matrix)."""
    a = inst.alpha_default if alpha is None else float(alpha)
    t0 = time.perf_counter()
    obj = objective(inst, a, precompute=(method == "naive"))
    if method == "naive":
        res = naive_greedy(obj, inst.budget)
    elif method == "lazy":
        res = lazy_greedy(obj, inst.budget)
    elif method == "stochastic":
        res = stochastic_greedy(obj, inst.budget, EPS, seed=derive_seed(inst.seed, seed, 2))
    else:
        raise ValueError(f"unknown method {method!r}")
    return {"method": method, "time_s": time.perf_counter() - t0, "gain_evals": int(res.gain_evals),
            "value": float(res.value), "gain": float(res.gain), "indices": res.indices}


# ---------------------------------------------------------------- screen 5: guarantee
def guarantee(inst: Instance, n: int = 30, budget: int = 5, instance: int = 0,
              stoch_runs: int = 10, random_runs: int = 200) -> dict:
    """Random n-candidate sub-instance (labelled set unchanged); brute-force OPT vs greedy.

    Ratios are on the gain over f(empty), the form the (1 - 1/e) guarantee is stated in.
    """
    rng = make_rng(derive_seed(inst.seed, GUARANTEE_KEY, n, budget, instance))
    idx = np.sort(rng.choice(inst.n, size=n, replace=False))
    U, w, E = inst.U[idx], inst.w[idx], inst.emb[idx]
    a = equal_potential_alpha(U, w, E, inst.emb_labeled, BETA, budget, center=True)
    obj = Objective(U, w, E, inst.emb_labeled, a, BETA, precompute=True, center=True)
    f0 = obj.empty_value()
    t = time.perf_counter()
    best, opt = brute_force_opt(obj, budget)
    t_opt = time.perf_counter() - t
    t = time.perf_counter()
    g = lazy_greedy(obj, budget)
    t_greedy = time.perf_counter() - t
    denom = opt - f0

    def ratio(v: float) -> float:
        return (v - f0) / denom if denom > 1e-12 else 1.0

    stoch = [ratio(stochastic_greedy(obj, budget, EPS, seed=derive_seed(instance, r)).value)
             for r in range(stoch_runs)]
    rnd = [ratio(obj.value(rng.choice(n, size=budget, replace=False))) for _ in range(random_runs)]
    return {"n": n, "budget": budget, "subsets": math.comb(n, budget), "alpha": a, "opt": opt, "f_empty": f0,
            "opt_indices": idx[best], "greedy_indices": idx[g.indices],
            "ratio": {"greedy": ratio(g.value), "stochastic": float(np.mean(stoch)), "random": float(np.mean(rnd))},
            "time_opt_s": t_opt, "time_greedy_s": t_greedy, "gain_evals_greedy": int(g.gain_evals)}
