"""Experiment 10.2: runtime scaling of the greedy variants (BUILD_PLAN Module 7, CPU)

    python -m src.exp_runtime

Synthetic L2-normalised 512-d embeddings, U and w uniform in [0, 1], 50 labelled points,
B = 100, centred embeddings, alpha = 1/B (the alpha rule is not what is being timed).
  naive       precomputed N x N similarity matrix (build time included), N <= 10k
  lazy        similarity columns on demand, all N
  stochastic  similarity columns on demand, eps = 0.1, all N
Median of 3 repeats of wall time; gain evaluations recorded.

Outputs: results/exp_runtime.csv (one row per method x N x repeat; resumable, small N first),
         results/figures/runtime_scaling.png
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from src.selection.greedy import lazy_greedy, naive_greedy, stochastic_greedy
from src.selection.objective import Objective
from src.utils.seed import derive_seed, make_rng

SIZES = [1000, 2000, 5000, 10000, 20000]
NAIVE_MAX = 10000
BUDGET, DIM, N_LABELED, EPS, REPEATS = 100, 512, 50, 0.1, 3
METHODS = ["naive", "lazy", "stochastic"]
FIELDS = ["method", "n", "repeat", "time_s", "build_s", "gain_evals", "value"]


def instance(n: int, seed: int):
    rng = make_rng(seed)
    unit = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)  # noqa: E731
    emb = unit(rng.normal(size=(n, DIM)).astype(np.float32))
    lab = unit(rng.normal(size=(N_LABELED, DIM)).astype(np.float32))
    return rng.random(n), rng.random(n), emb, lab


def time_one(method: str, n: int, rep: int) -> dict:
    U, w, E, L = instance(n, derive_seed(7, n))  # same instance for every method and repeat
    t0 = time.perf_counter()
    obj = Objective(U, w, E, L, alpha=1.0 / BUDGET, beta=1.0, precompute=(method == "naive"), center=True)
    build = time.perf_counter() - t0
    if method == "naive":
        res = naive_greedy(obj, BUDGET)
    elif method == "lazy":
        res = lazy_greedy(obj, BUDGET)
    else:
        res = stochastic_greedy(obj, BUDGET, EPS, seed=derive_seed(n, rep))
    total = time.perf_counter() - t0
    return {"method": method, "n": n, "repeat": rep, "time_s": total, "build_s": build,
            "gain_evals": res.gain_evals, "value": res.value}


def run(out_csv: Path) -> None:
    done = set()
    if out_csv.exists():
        with open(out_csv, newline="", encoding="utf-8") as f:
            done = {(r["method"], int(r["n"]), int(r["repeat"])) for r in csv.DictReader(f)}
    else:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, FIELDS).writeheader()
    for n in SIZES:
        for method in METHODS:
            if method == "naive" and n > NAIVE_MAX:
                continue
            for rep in range(REPEATS):
                if (method, n, rep) in done:
                    continue
                row = time_one(method, n, rep)
                with open(out_csv, "a", newline="", encoding="utf-8") as f:
                    csv.DictWriter(f, FIELDS).writerow(row)
                print(f"  {method:10s} N={n:6d} rep {rep}: {row['time_s']:8.2f}s  "
                      f"(build {row['build_s']:.2f}s)  {row['gain_evals']:>9,} gain evals", flush=True)


def fit_slope(n, y) -> float:
    return float(np.polyfit(np.log(n), np.log(y), 1)[0])


def summarize_and_plot(out_csv: Path, fig_path: Path) -> None:
    import pandas as pd
    from src.plotting import METHOD_COLORS, TEXT_SECONDARY, apply_style, plt, save

    df = pd.read_csv(out_csv)
    med = df.groupby(["method", "n"]).agg(time_s=("time_s", "median"), gain_evals=("gain_evals", "median"),
                                          value=("value", "median")).reset_index()
    print("\nmedian over repeats:")
    print(med.pivot(index="n", columns="method", values="time_s").reindex(columns=METHODS).round(2)
          .to_string(header=[f"{m} time (s)" for m in METHODS]))
    print(med.pivot(index="n", columns="method", values="gain_evals").reindex(columns=METHODS)
          .to_string(header=[f"{m} gain evals" for m in METHODS]))
    for m in METHODS:
        sub = med[med.method == m]
        print(f"{m:10s} slope: time {fit_slope(sub.n, sub.time_s):.2f}   gain evals {fit_slope(sub.n, sub.gain_evals):.2f}")
    both = med.pivot(index="n", columns="method", values="value").dropna()
    if {"naive", "lazy"} <= set(both.columns):
        print(f"lazy == naive objective value at every N: {np.allclose(both.naive, both.lazy, atol=1e-6)}")

    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, col, ylabel, title in (
        (axes[0], "time_s", "Wall time (s)", "Runtime"),
        (axes[1], "gain_evals", "Marginal-gain evaluations", "Gain evaluations"),
    ):
        for m in METHODS:
            sub = med[med.method == m].sort_values("n")
            if sub.empty:
                continue
            slope = fit_slope(sub.n, sub[col])
            ax.plot(sub.n, sub[col], marker="o", markersize=6, color=METHOD_COLORS[m],
                    markeredgecolor="white", markeredgewidth=1,
                    label=f"{m.capitalize()} (slope {slope:.2f})" if col == "time_s" else None)
            last = sub.iloc[-1]
            ax.annotate(m.capitalize(), (last.n, last[col]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=9, color=TEXT_SECONDARY)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Pool size N (log scale)")
        ax.set_ylabel(f"{ylabel} (log scale)")
        ax.set_title(title, loc="left")
        ax.set_xlim(right=max(SIZES) * 2.2)
    fig.suptitle(f"Greedy scaling with pool size (B = {BUDGET}, {DIM}-d embeddings, median of {REPEATS})",
                 x=0.01, ha="left", fontsize=13, fontweight="semibold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06),
               title="Runtime slope on log-log axes (time ∝ N^slope)", title_fontsize=9)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    print(f"saved {save(fig, fig_path)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="results/exp_runtime.csv")
    parser.add_argument("--fig", default="results/figures/runtime_scaling.png")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if not args.plot_only:
        run(Path(args.out))
    summarize_and_plot(Path(args.out), Path(args.fig))


if __name__ == "__main__":
    main()
