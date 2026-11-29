"""Experiment 10.1: how close does greedy get to the exact optimum? (BUILD_PLAN Module 7, CPU)

    python -m src.exp_approx [--scores results/scores/diag_better_s0_n300.npz]

100 small instances, N in {20, 30, 40} x B in {3, 4, 5}:
  - 50 "real": random subsets of a cached round's pool scores (U, w, embeddings; the round's
    labelled embeddings as L)
  - 50 "synthetic": clustered unit embeddings, U and w uniform in [0, 1]
Each instance uses the method's settings: centred embeddings, beta = 1, equal-potential alpha.

For each instance: OPT (brute force), naive, lazy, stochastic (mean of 10 runs, eps = 0.1),
random (mean of 100 random subsets). Reported ratio = (f(S) - f(∅)) / (OPT - f(∅)).

Outputs: results/exp_approx.csv (one row per instance x method; resumable),
         results/figures/approx_ratio.png
"""
from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np

from src.selection.exact import brute_force_opt
from src.selection.greedy import equal_potential_alpha, lazy_greedy, naive_greedy, stochastic_greedy
from src.selection.objective import Objective
from src.utils.seed import derive_seed, make_rng

SIZES = [(n, b) for n in (20, 30, 40) for b in (3, 4, 5)]
N_REAL = N_SYNTH = 50
EPS, STOCH_RUNS, RANDOM_RUNS, BETA = 0.1, 10, 100, 1.0
BOUND = 1 - 1 / math.e
FIELDS = ["instance", "source", "n", "budget", "method", "ratio", "value", "opt", "f_empty", "alpha",
          "gain_evals", "time_s"]
METHODS = ["naive", "lazy", "stochastic", "random"]


def unit(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def real_instance(scores: dict, n: int, rng) -> tuple:
    idx = np.sort(rng.choice(len(scores["U"]), size=n, replace=False))
    return scores["U"][idx], scores["w"][idx], scores["emb_pool"][idx], scores["emb_labeled"]


def synthetic_instance(n: int, rng, d: int = 32, clusters: int = 4, n_lab: int = 5) -> tuple:
    centers = unit(rng.normal(size=(clusters, d)))
    emb = unit(centers[rng.integers(clusters, size=n)] + 0.6 * rng.normal(size=(n, d)) / math.sqrt(d) * 3)
    lab = unit(centers[rng.integers(clusters, size=n_lab)] + 0.6 * rng.normal(size=(n_lab, d)) / math.sqrt(d) * 3)
    return rng.random(n), rng.random(n), emb, lab


def evaluate_instance(inst_id: int, source: str, n: int, budget: int, data: tuple) -> list[dict]:
    U, w, E, L = data
    alpha = equal_potential_alpha(U, w, E, L, BETA, budget)
    obj = Objective(U, w, E, L, alpha, BETA, center=True)
    f0 = obj.empty_value()
    t = time.perf_counter()
    _, opt = brute_force_opt(obj, budget)
    t_opt = time.perf_counter() - t
    denom = opt - f0

    def ratio(v):
        return (v - f0) / denom if denom > 1e-12 else 1.0

    rows = [{"method": "opt", "value": opt, "ratio": 1.0, "gain_evals": math.comb(n, budget), "time_s": t_opt}]
    for name, fn in (("naive", naive_greedy), ("lazy", lazy_greedy)):
        t = time.perf_counter()
        res = fn(obj, budget)
        rows.append({"method": name, "value": res.value, "ratio": ratio(res.value),
                     "gain_evals": res.gain_evals, "time_s": time.perf_counter() - t})
    t = time.perf_counter()
    stoch = [stochastic_greedy(obj, budget, EPS, derive_seed(inst_id, run)) for run in range(STOCH_RUNS)]
    rows.append({"method": "stochastic", "value": float(np.mean([r.value for r in stoch])),
                 "ratio": float(np.mean([ratio(r.value) for r in stoch])),
                 "gain_evals": float(np.mean([r.gain_evals for r in stoch])),
                 "time_s": (time.perf_counter() - t) / STOCH_RUNS})
    rng = make_rng(derive_seed(inst_id, 999))
    rand_vals = [obj.value(rng.choice(n, size=budget, replace=False)) for _ in range(RANDOM_RUNS)]
    rows.append({"method": "random", "value": float(np.mean(rand_vals)),
                 "ratio": float(np.mean([ratio(v) for v in rand_vals])), "gain_evals": 0, "time_s": 0.0})
    for r in rows:
        r.update({"instance": inst_id, "source": source, "n": n, "budget": budget, "opt": opt,
                  "f_empty": f0, "alpha": alpha})
    return rows


def run(scores_path: Path, out_csv: Path) -> None:
    scores = dict(np.load(scores_path))
    done = set()
    if out_csv.exists():
        with open(out_csv, newline="", encoding="utf-8") as f:
            done = {int(r["instance"]) for r in csv.DictReader(f)}
    else:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, FIELDS).writeheader()
    plan = [(i, "real" if i < N_REAL else "synthetic", *SIZES[i % len(SIZES)]) for i in range(N_REAL + N_SYNTH)]
    t0 = time.perf_counter()
    for inst_id, source, n, budget in plan:
        if inst_id in done:
            continue
        rng = make_rng(derive_seed(2024, inst_id))
        data = real_instance(scores, n, rng) if source == "real" else synthetic_instance(n, rng)
        rows = evaluate_instance(inst_id, source, n, budget, data)
        with open(out_csv, "a", newline="", encoding="utf-8") as f:  # one instance at a time: resumable
            csv.DictWriter(f, FIELDS).writerows(rows)
        greedy_ratio = next(r["ratio"] for r in rows if r["method"] == "lazy")
        print(f"  instance {inst_id:3d} {source:9s} N={n} B={budget}  greedy ratio {greedy_ratio:.4f}  "
              f"({time.perf_counter() - t0:.0f}s)")


def summarize_and_plot(out_csv: Path, fig_path: Path) -> None:
    import pandas as pd
    from src.plotting import METHOD_COLORS, REFERENCE, TEXT_SECONDARY, apply_style, plt, save

    df = pd.read_csv(out_csv)
    df = df[df.method != "opt"]
    print("\napproximation ratio (f(S) - f(empty)) / (OPT - f(empty)):")
    summary = df.groupby(["method", "source"]).ratio.agg(["min", "median", "mean"]).unstack("source")
    print(summary.reindex(METHODS).round(4).to_string())
    for m in ("naive", "lazy"):
        worst = df[df.method == m].ratio.min()
        print(f"{m:6s} worst ratio {worst:.4f}  -> {'PASS' if worst >= BOUND - 1e-9 else 'FAIL'} (bound {BOUND:.3f})")
    ev = df[df.method.isin(["naive", "lazy"])].pivot_table(index="instance", columns="method", values="gain_evals")
    print(f"lazy used fewer gain evaluations than naive on {(ev.lazy < ev.naive).mean():.0%} of instances "
          f"(mean {ev.lazy.mean():.1f} vs {ev.naive.mean():.1f})")

    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, source in zip(axes, ("real", "synthetic")):
        sub = df[df.source == source]
        data = [sub[sub.method == m].ratio.values for m in METHODS]
        bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False,
                        medianprops={"color": "#191919", "linewidth": 1.5},
                        whiskerprops={"color": TEXT_SECONDARY}, capprops={"color": TEXT_SECONDARY},
                        flierprops={"marker": "o", "markersize": 4, "markerfacecolor": TEXT_SECONDARY,
                                    "markeredgecolor": "none", "alpha": 0.6})
        for patch, m in zip(bp["boxes"], METHODS):
            patch.set_facecolor(METHOD_COLORS[m])
            patch.set_alpha(0.35)
            patch.set_edgecolor(METHOD_COLORS[m])
            patch.set_linewidth(1.5)
        jitter = make_rng(0)
        for i, (m, vals) in enumerate(zip(METHODS, data), start=1):  # every instance, so collapsed boxes stay visible
            ax.scatter(i + jitter.uniform(-0.15, 0.15, len(vals)), vals, s=14, color=METHOD_COLORS[m],
                       edgecolors="white", linewidths=0.6, zorder=3)
        ax.axhline(BOUND, color=REFERENCE, linestyle="--", linewidth=1.2, zorder=1)
        ax.text(0.55, BOUND + 0.015, f"guarantee 1 − 1/e ≈ {BOUND:.3f}", va="bottom", ha="left", fontsize=9,
                color=TEXT_SECONDARY)
        ax.set_xticks(range(1, len(METHODS) + 1), [m.capitalize() for m in METHODS])
        ax.set_title(f"{source.capitalize()} instances (n = {sub.instance.nunique()})", loc="left")
        ax.set_ylim(min(0, df.ratio.min() - 0.05), 1.05)
    axes[0].set_ylabel("Approximation ratio  (f(S) − f(∅)) / (OPT − f(∅))")
    fig.suptitle("Greedy vs exact optimum (N ∈ {20, 30, 40}, B ∈ {3, 4, 5})", x=0.01, ha="left",
                 fontsize=13, fontweight="semibold")
    fig.tight_layout()
    print(f"saved {save(fig, fig_path)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scores", default="results/scores/diag_better_s0_n300.npz",
                        help="cached round scores used for the real instances")
    parser.add_argument("--out", default="results/exp_approx.csv")
    parser.add_argument("--fig", default="results/figures/approx_ratio.png")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if not args.plot_only:
        run(Path(args.scores), Path(args.out))
    summarize_and_plot(Path(args.out), Path(args.fig))


if __name__ == "__main__":
    main()
