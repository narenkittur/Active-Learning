"""Figures and tables for the report (BUILD_PLAN Module 9). CPU only, no training.

    python -m src.analyze                         # everything, from results/
    python -m src.analyze --no-images             # skip the qualitative grid (needs data/)

Reads results/metrics/*.csv, results/selected/*.json and data/manifest.json (and, for the
image grid, data/images.npy plus class names through the oracle). Writes to results/figures/:

  1  learning_curves.png, learning_curves_demo.png    test_mixed accuracy vs labels, mean + spread
  2  aulc_table.{csv,md,tex}                           AULC, every strategy x test set
     aulc_per_seed.csv, paired_diff.{csv,md,tex}       full minus each baseline (hypothesis A.2)
     final_round.{csv,md,tex}                          accuracy at the last round (+ ceiling)
  3  per_condition_final.png                           final-round accuracy per corruption
  4  approx_ratio.png        (re-plotted from results/exp_approx.csv, Module 7)
  5  runtime_scaling.png     (re-plotted from results/exp_runtime.csv, Module 7)
  6  selection_time.{csv,md,tex}                       select / score / train time, gain evals
  7  corrupted_share.png, corrupted_share.csv          share of picks corrupted in the manifest
                                                       (a sanity check, NOT evidence of superiority)
  8  qualitative_grid.png                              first batch: full vs uncertainty

AULC = trapezoid area under accuracy vs n_labeled, divided by the label range, so it is a mean
accuracy on the same 0-1 scale. Runs with missing rounds are left out of AULC and reported.

Spread over seeds: with >= 3 seeds, mean ± sample std; with 2 seeds, the mean followed by both
seed values, e.g. '86.2 (85.9, 86.6)', because a std from two numbers is unreliable. Figure
bands and whiskers follow the same rule (± std, or the range of the two seeds).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

STRATEGY_ORDER = ["random", "random_aug", "uncertainty", "coreset", "instability_topk", "full",
                  "full_aug", "coverage_only"]
DEMO = ["random", "random_aug", "instability_topk", "full"]
LABELS = {"random": "Random", "random_aug": "Random + aug", "uncertainty": "Uncertainty",
          "coreset": "Core-set", "instability_topk": "Instability top-k", "full": "Full (ours)",
          "full_aug": "Full + aug", "coverage_only": "Coverage only", "ceiling": "Ceiling"}
TEST_SETS = ["test_clean", "test_mixed", "test_brightness", "test_blur", "test_occlusion",
             "test_sev4", "test_motion", "test_noise"]
CONDITIONS = ["test_brightness", "test_blur", "test_occlusion", "test_sev4", "test_motion", "test_noise"]
PRIMARY = "test_mixed"
MIN_SEEDS_FOR_STD = 3  # fewer seeds: report the seed values, not a std
SHORT_CLASS = {"Spider_mites Two-spotted_spider_mite": "Spider mites", "Tomato_Yellow_Leaf_Curl_Virus": "Yellow leaf curl",
               "Tomato_mosaic_virus": "Mosaic virus"}
MARKERS = {"random": "o", "random_aug": "s", "uncertainty": "^", "coreset": "D",
           "instability_topk": "v", "full": "P", "full_aug": "X", "coverage_only": "h"}


def strategy_colors() -> dict:
    """Fixed entity -> colour map (categorical slots in fixed order; random keeps its Module 7 colour)."""
    from src.plotting import SLOTS
    return {"full": SLOTS[0], "uncertainty": SLOTS[1], "coreset": SLOTS[2], "random": SLOTS[3],
            "random_aug": SLOTS[4], "instability_topk": SLOTS[5], "full_aug": SLOTS[6],
            "coverage_only": SLOTS[7]}


def marker_kw(s: str, size: float = 6) -> dict:
    """Marker styling; the thin 'P' of `full` gets a bigger size and a lighter white edge."""
    big = s == "full"
    return {"marker": MARKERS.get(s, "o"), "markersize": size + 2 if big else size, "markeredgecolor": "white",
            "markeredgewidth": 0.5 if big else 1}


def short(test_set: str) -> str:
    return test_set.replace("test_", "")


def ordered(strategies) -> list[str]:
    present = set(strategies)
    return [s for s in STRATEGY_ORDER if s in present] + sorted(present - set(STRATEGY_ORDER))


# ---------------------------------------------------------------- loading
def load_metrics(results_dir: Path) -> pd.DataFrame:
    """All per-run metrics CSVs (including the ceiling), typed."""
    paths = sorted((results_dir / "metrics").glob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"no metrics CSVs in {results_dir / 'metrics'}")
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    for c in ("seed", "round", "n_labeled"):
        df[c] = df[c].astype(int)
    return df


def load_selections(results_dir: Path) -> list[dict]:
    out = []
    for p in sorted((results_dir / "selected").glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        out.append(d)
    return out


# ---------------------------------------------------------------- numbers
def aulc(n_labeled, accuracy) -> float:
    """Trapezoid area under accuracy vs n_labeled, normalised by the label range."""
    n = np.asarray(n_labeled, dtype=float)
    a = np.asarray(accuracy, dtype=float)
    order = np.argsort(n)
    n, a = n[order], a[order]
    if len(n) == 1 or n[-1] == n[0]:
        return float(a.mean())
    return float(np.sum((a[1:] + a[:-1]) / 2 * np.diff(n)) / (n[-1] - n[0]))


def complete_runs(al: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Keep (strategy, seed) runs that have every round 0..R (R = max round seen); list the rest."""
    if al.empty:
        return al, []
    R = int(al["round"].max())
    rounds = al.groupby(["strategy", "seed"])["round"].nunique()
    full = rounds[rounds == R + 1].index
    dropped = [f"{s} seed {k} ({n}/{R + 1} rounds)" for (s, k), n in rounds.items() if n != R + 1]
    keep = al.set_index(["strategy", "seed"]).index.isin(full)
    return al[keep].copy(), dropped


def aulc_per_seed(al: pd.DataFrame) -> pd.DataFrame:
    rows = [{"strategy": s, "seed": k, "test_set": t, "aulc": aulc(g["n_labeled"], g["accuracy"])}
            for (s, k, t), g in al.groupby(["strategy", "seed", "test_set"])]
    return pd.DataFrame(rows, columns=["strategy", "seed", "test_set", "aulc"])


def mean_std(df: pd.DataFrame, keys: list[str], value: str) -> pd.DataFrame:
    """mean, sample std (NaN for one seed), n, and min / max (lo, hi) over seeds."""
    g = df.groupby(keys)[value]
    return pd.DataFrame({"mean": g.mean(), "std": g.std(ddof=1), "n": g.count(),
                         "lo": g.min(), "hi": g.max()}).reset_index()


def paired_diff(per_seed: pd.DataFrame, ours: str = "full") -> pd.DataFrame:
    """Per test set: AULC(ours) - AULC(baseline) over seeds both have; mean, std, wins."""
    wide = per_seed.pivot_table(index=["test_set", "seed"], columns="strategy", values="aulc")
    if ours not in wide.columns:
        return pd.DataFrame(columns=["baseline", "test_set", "mean_diff", "std_diff", "lo_diff", "hi_diff",
                                     "wins", "n"])
    rows = []
    for base in ordered(wide.columns):
        if base == ours:
            continue
        for t in TEST_SETS:
            if t not in wide.index.get_level_values(0):
                continue
            d = (wide.loc[t, ours] - wide.loc[t, base]).dropna()
            if d.empty:
                continue
            rows.append({"baseline": base, "test_set": t, "mean_diff": d.mean(),
                         "std_diff": d.std(ddof=1) if len(d) > 1 else np.nan,
                         "lo_diff": d.min(), "hi_diff": d.max(),
                         "wins": int((d > 0).sum()), "n": len(d)})
    return pd.DataFrame(rows)


def corrupted_share(selections: list[dict], manifest_pool: list[dict]) -> pd.DataFrame:
    """Per (strategy, seed, round): share of the picked batch that is corrupted, overall and by type."""
    rows = []
    for d in selections:
        types = [manifest_pool[p]["type"] for p in d["pool_positions"]]
        n = len(types)
        row = {"strategy": d["strategy"], "seed": d["seed"], "round": d["round"], "n": n,
               "corrupted": sum(t != "clean" for t in types) / n}
        for t in ("brightness", "blur", "occlusion"):
            row[t] = sum(x == t for x in types) / n
        rows.append(row)
    return pd.DataFrame(rows, columns=["strategy", "seed", "round", "n", "corrupted",
                                       "brightness", "blur", "occlusion"])


def selection_time(selections: list[dict], al: pd.DataFrame) -> pd.DataFrame:
    """Mean per selection round over seeds: select time, score time, gain evals; train time per round."""
    sel = pd.DataFrame([{"strategy": d["strategy"], "select_time_s": d.get("select_time_s"),
                         "score_time_s": d.get("score_time_s"), "gain_evals": d.get("gain_evals")}
                        for d in selections])
    out = sel.groupby("strategy").agg(select_time_s=("select_time_s", "mean"),
                                      score_time_s=("score_time_s", "mean"),
                                      gain_evals=("gain_evals", "mean"),
                                      rounds=("select_time_s", "size"))
    train = al[al.test_set == PRIMARY].groupby("strategy")["train_time_s"].mean().rename("train_time_s")
    out = out.join(train, how="outer").reset_index()
    return out.set_index("strategy").loc[ordered(out.strategy)].reset_index()


# ---------------------------------------------------------------- table export
def fmt_pm(mean: float, std: float, scale: float = 100, digits: int = 1, pm: str = "±") -> str:
    if pd.isna(mean):
        return ""
    if pd.isna(std):
        return f"{mean * scale:.{digits}f}"
    return f"{mean * scale:.{digits}f} {pm} {std * scale:.{digits}f}"


def fmt_stat(mean: float, std: float, n: int, lo: float, hi: float, scale: float = 100, digits: int = 1,
             pm: str = "±") -> str:
    """>= MIN_SEEDS_FOR_STD seeds: 'mean ± std'; 2 seeds: 'mean (seed values)'; 1 seed: 'mean'."""
    if pd.isna(mean):
        return ""
    if n >= MIN_SEEDS_FOR_STD:
        return fmt_pm(mean, std, scale, digits, pm)
    if n == 2:
        return f"{mean * scale:.{digits}f} ({lo * scale:.{digits}f}, {hi * scale:.{digits}f})"
    return f"{mean * scale:.{digits}f}"


def spread_note(n: int) -> str:
    if n >= MIN_SEEDS_FOR_STD:
        return f"Mean ± sample std over {n} seeds."
    if n == 2:
        return "Mean over 2 seeds, followed by the two seed values (lower, higher)."
    return "One seed."


def to_markdown(table: pd.DataFrame) -> str:
    cols = list(table.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in table.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |")
    return "\n".join(lines) + "\n"


def to_latex(table: pd.DataFrame) -> str:
    def esc(v) -> str:
        s = "" if pd.isna(v) else str(v)
        return (s.replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%")
                .replace("&", r"\&").replace("±", r"$\pm$"))
    cols = list(table.columns)
    lines = [r"\begin{tabular}{l" + "r" * (len(cols) - 1) + "}", r"\toprule",
             " & ".join(esc(c) for c in cols) + r" \\", r"\midrule"]
    lines += [" & ".join(esc(v) for v in r) + r" \\" for _, r in table.iterrows()]
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def export_table(table: pd.DataFrame, out_dir: Path, stem: str, note: str | None = None) -> list[Path]:
    """CSV + Markdown + LaTeX; the optional note goes under the Markdown table and as a LaTeX comment."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{stem}.csv", out_dir / f"{stem}.md", out_dir / f"{stem}.tex"]
    table.to_csv(paths[0], index=False)
    paths[1].write_text(to_markdown(table) + (f"\n{note}\n" if note else ""), encoding="utf-8")
    paths[2].write_text((f"% {note}\n" if note else "") + to_latex(table), encoding="utf-8")
    return paths


def aulc_wide(summary: pd.DataFrame) -> pd.DataFrame:
    """Strategy rows x test-set columns of mean + spread (percent; see fmt_stat)."""
    rows = []
    for s in ordered(summary.strategy):
        sub = summary[summary.strategy == s].set_index("test_set")
        row = {"strategy": LABELS.get(s, s)}
        for t in TEST_SETS:
            if t in sub.index:
                r = sub.loc[t]
                row[short(t)] = fmt_stat(r["mean"], r["std"], int(r["n"]), r["lo"], r["hi"])
            else:
                row[short(t)] = ""
        row["seeds"] = int(sub["n"].max())
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures
def _curve_stats(al: pd.DataFrame, test_set: str) -> pd.DataFrame:
    sub = al[al.test_set == test_set]
    return mean_std(sub, ["strategy", "n_labeled"], "accuracy")


def plot_learning_curves(al: pd.DataFrame, ceiling: pd.DataFrame, strategies: list[str], path: Path,
                         test_set: str = PRIMARY) -> Path:
    from src.plotting import REFERENCE, TEXT_SECONDARY, apply_style, plt, save
    colors = strategy_colors()
    stats = _curve_stats(al, test_set)
    n_seeds = int(al.groupby("strategy").seed.nunique().max())
    apply_style()
    fig, ax = plt.subplots(figsize=(8, 5))
    strategies = [s for s in strategies if s in set(stats.strategy)]
    direct = len(strategies) <= 4
    ends = []
    for s in strategies:
        sub = stats[stats.strategy == s].sort_values("n_labeled")
        x, m = sub.n_labeled.to_numpy(), sub["mean"].to_numpy() * 100
        if n_seeds >= MIN_SEEDS_FOR_STD:
            sd = np.nan_to_num(sub["std"].to_numpy() * 100)
            low, high = m - sd, m + sd
        else:
            low, high = sub["lo"].to_numpy() * 100, sub["hi"].to_numpy() * 100
        if n_seeds > 1:
            ax.fill_between(x, low, high, color=colors[s], alpha=0.14, lw=0)
        ax.plot(x, m, color=colors[s], **marker_kw(s), label=LABELS[s], lw=2.6 if s == "full" else 2.0, zorder=3)
        ends.append([s, x[-1], m[-1]])
    if direct and ends:  # direct labels at the right end, nudged apart
        ends.sort(key=lambda e: e[2])
        for i in range(1, len(ends)):
            ends[i][2] = max(ends[i][2], ends[i - 1][2] + 1.1)
        for s, x, y in ends:
            ax.annotate(LABELS[s], (x, y), xytext=(8, 0), textcoords="offset points", va="center",
                        fontsize=9, color=TEXT_SECONDARY)
    cs = ceiling[ceiling.test_set == test_set]
    if not cs.empty:
        c = cs.accuracy.mean() * 100
        ax.axhline(c, color=REFERENCE, ls="--", lw=1.2, zorder=1)
        ax.annotate(f"Ceiling, all {int(cs.n_labeled.iloc[0]):,} labels: {c:.1f}%",
                    (ax.get_xlim()[0], c), xytext=(4, 4), textcoords="offset points",
                    fontsize=9, color=TEXT_SECONDARY)
    ax.set_xticks(sorted(stats.n_labeled.unique()))
    ax.set_xlabel("Labelled images")
    ax.set_ylabel(f"Accuracy on {short(test_set)} test set (%)")
    band = {1: "one seed", 2: "mean of 2 seeds, band spans both"}.get(n_seeds, f"mean ± std, {n_seeds} seeds")
    ax.set_title(f"Learning curves ({band})", loc="left")
    if direct:
        ax.set_xlim(right=ax.get_xlim()[1] + (ax.get_xlim()[1] - ax.get_xlim()[0]) * 0.18)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=min(len(strategies), 3))
    fig.tight_layout()
    return save(fig, path)


def plot_per_condition(final: pd.DataFrame, ceiling: pd.DataFrame, path: Path) -> Path:
    """Dot + whisker per strategy within each corruption condition (final round); ceiling as a dash."""
    from src.plotting import REFERENCE, apply_style, plt, save
    colors = strategy_colors()
    apply_style()
    strategies = ordered(final.strategy)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    width = 0.8
    step = width / max(len(strategies), 1)
    for j, s in enumerate(strategies):
        sub = final[final.strategy == s].set_index("test_set")
        xs, ms, below, above = [], [], [], []
        for i, t in enumerate(CONDITIONS):
            if t in sub.index:
                r = sub.loc[t]
                m = r["mean"] * 100
                xs.append(i - width / 2 + step * (j + 0.5))
                ms.append(m)
                if r["n"] >= MIN_SEEDS_FOR_STD:
                    below.append(np.nan_to_num(r["std"] * 100))
                    above.append(below[-1])
                else:  # whisker = range of the seeds (zero for one seed)
                    below.append(m - r["lo"] * 100)
                    above.append(r["hi"] * 100 - m)
        ax.errorbar(xs, ms, yerr=[below, above], fmt="none", ecolor=colors[s], elinewidth=1.2, zorder=2)
        ax.plot(xs, ms, ls="none", color=colors[s], **marker_kw(s, 7.5), label=LABELS[s], zorder=3)
    for i, t in enumerate(CONDITIONS):
        cs = ceiling[ceiling.test_set == t]
        if not cs.empty:
            ax.hlines(cs.accuracy.mean() * 100, i - width / 2, i + width / 2, colors=REFERENCE, linestyles="--",
                      lw=1.2, zorder=2, label="Ceiling (all labels)" if i == 0 else None)
        if i:
            ax.axvline(i - 0.5, color="#e6e6e6", lw=0.8, zorder=0)
    ax.set_xticks(range(len(CONDITIONS)), [short(t) for t in CONDITIONS])
    ax.grid(axis="x", visible=False)
    ax.set_xlim(-0.5, len(CONDITIONS) - 0.5)
    ax.set_ylabel("Accuracy at the final round (%)")
    n_lab = int(final.n_labeled.max()) if "n_labeled" in final else None
    n_seeds = int(final["n"].max())
    spread = {1: "one seed", 2: "mean of 2 seeds, whiskers span both"}.get(n_seeds, f"mean ± std, {n_seeds} seeds")
    ax.set_title(f"Accuracy per corruption at {n_lab} labels ({spread})" if n_lab
                 else f"Accuracy per corruption at the final round ({spread})", loc="left")
    ax.axvline(2.5, color="#b3b3b3", lw=1.2, zorder=0)
    ax.set_xlabel("probing corruptions, sev 1-3 (used for scoring)          |          "
                  "held-out corruptions (never used for scoring or training)", fontsize=9, color="#666666")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4)
    fig.tight_layout()
    return save(fig, path)


def plot_corrupted_share(share: pd.DataFrame, base_rate: float, path: Path) -> Path:
    from src.plotting import REFERENCE, TEXT_SECONDARY, apply_style, plt, save
    colors = strategy_colors()
    apply_style()
    stats = mean_std(share, ["strategy", "round"], "corrupted")
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for s in ordered(stats.strategy):
        sub = stats[stats.strategy == s].sort_values("round")
        x = sub["round"].to_numpy() + 1
        ax.plot(x, sub["mean"] * 100, color=colors[s], **marker_kw(s), label=LABELS[s],
                lw=2.6 if s == "full" else 2.0, zorder=3)
    ax.axhline(base_rate * 100, color=REFERENCE, ls="--", lw=1.2, zorder=1)
    ax.annotate(f"Pool base rate {base_rate:.0%}", (ax.get_xlim()[0], base_rate * 100), xytext=(4, 4),
                textcoords="offset points", fontsize=9, color=TEXT_SECONDARY)
    ax.set_xticks(sorted(stats["round"].unique() + 1))
    ax.set_xlabel("Selected batch (added before round)")
    ax.set_ylabel("Corrupted share of the batch (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Corrupted share of each selected batch (mean over seeds)", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
    notes = ["A sanity check that selection finds failure cases, not evidence that a strategy is better."]
    if {"random", "random_aug"} <= set(stats.strategy):
        notes.append("Random and Random + aug draw identical batches (same seed; only training differs), "
                     "so their lines overlap.")
    fig.text(0.01, -0.06, "\n".join(notes), fontsize=8.5, color=TEXT_SECONDARY, va="top")
    fig.tight_layout()
    return save(fig, path)


def plot_qualitative(results_dir: Path, data_dir: Path, path: Path, seed: int = 0, round_: int = 0,
                     strategies=("full", "uncertainty"), k: int = 16) -> Path | None:
    """k images from each strategy's first batch, as the model saw them (corruption applied)."""
    from src.data.corruptions import apply
    from src.data.datasets import load_images, load_json
    from src.data.oracle import Oracle
    from src.plotting import TEXT_PRIMARY, TEXT_SECONDARY, apply_style, plt, save

    picks = {}
    for s in strategies:
        p = results_dir / "selected" / f"{s}_s{seed}_r{round_}.json"
        if not p.exists():
            return None
        picks[s] = json.loads(p.read_text(encoding="utf-8"))["pool_positions"][:k]
    images = load_images(data_dir)
    splits, manifest = load_json(data_dir, "splits.json"), load_json(data_dir, "manifest.json")
    pool_rows = np.asarray(splits["pool"], dtype=np.int64)
    classes = [SHORT_CLASS.get(c.split("___")[-1], c.split("___")[-1].replace("_", " ")) for c in splits["classes"]]
    oracle = Oracle.from_data_dir(data_dir)  # class names only; these images were already labelled

    apply_style()
    side = int(np.ceil(np.sqrt(k)))
    fig = plt.figure(figsize=(len(strategies) * side * 1.45 + 0.3, side * 1.7 + 0.7))
    subfigs = fig.subfigures(1, len(strategies), wspace=0.04)
    for sf, s in zip(np.atleast_1d(subfigs), strategies):
        pos = np.asarray(picks[s], dtype=np.int64)
        labels = oracle.reveal(pos)
        specs = [manifest["pool"][p] for p in pos]
        n_cor = sum(sp["type"] != "clean" for sp in specs)
        sf.suptitle(f"{LABELS[s]}: first {len(pos)} picks ({n_cor} corrupted)", x=0.02, ha="left",
                    fontsize=11, fontweight="semibold", color=TEXT_PRIMARY)
        axes = sf.subplots(side, side)
        sf.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.01, wspace=0.06, hspace=0.32)
        for ax, p, lab, sp in zip(axes.ravel(), pos, labels, specs):
            ax.imshow(apply(images[pool_rows[p]], sp))
            tag = "clean" if sp["type"] == "clean" else f"{sp['type']} s{sp['severity']}"
            ax.set_title(f"{classes[lab]}\n{tag}", fontsize=7.5, color=TEXT_SECONDARY, pad=2)
        for ax in axes.ravel():
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for sp_ in ax.spines.values():
                sp_.set_visible(False)
    fig.suptitle(f"First selected batch, seed {seed}: same model, different selection rule", x=0.01, y=1.04,
                 ha="left", fontsize=13, fontweight="semibold")
    return save(fig, path)


# ---------------------------------------------------------------- driver
def analyze(results_dir: Path, data_dir: Path, out_dir: Path, images: bool = True, log=print) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    made: dict[str, list[Path]] = {}
    df = load_metrics(results_dir)
    ceiling = df[df.strategy == "ceiling"]
    al, dropped = complete_runs(df[df.strategy != "ceiling"])
    if dropped:
        log("left out of AULC and curves (incomplete): " + ", ".join(dropped))
    seeds = sorted(int(x) for x in al.seed.unique())
    log(f"strategies: {', '.join(ordered(al.strategy.unique()))} | seeds: {seeds} | "
        f"ceiling seeds: {sorted(int(x) for x in ceiling.seed.unique())}")

    # 1 learning curves
    strategies = ordered(al.strategy.unique())
    made["learning_curves"] = [plot_learning_curves(al, ceiling, strategies, out_dir / "learning_curves.png"),
                               plot_learning_curves(al, ceiling, DEMO, out_dir / "learning_curves_demo.png")]

    # 2 AULC tables
    per_seed = aulc_per_seed(al)
    per_seed.to_csv(out_dir / "aulc_per_seed.csv", index=False)
    summary = mean_std(per_seed, ["strategy", "test_set"], "aulc")
    n_seeds = int(summary["n"].max())
    made["aulc_table"] = export_table(aulc_wide(summary), out_dir, "aulc_table",
                                      note=f"AULC (%), normalised by the label range. {spread_note(n_seeds)}")
    pdiff = paired_diff(per_seed)
    if not pdiff.empty:
        pd_table = pdiff[pdiff.test_set == PRIMARY].assign(
            baseline=lambda d: d.baseline.map(lambda s: LABELS.get(s, s)),
            **{"full − baseline (AULC pts)": lambda d: [fmt_stat(m, s, n, lo, hi, digits=2) for m, s, n, lo, hi in
                                                       zip(d.mean_diff, d.std_diff, d.n, d.lo_diff, d.hi_diff)],
               "full wins": lambda d: [f"{w}/{n}" for w, n in zip(d.wins, d.n)]},
        )[["baseline", "full − baseline (AULC pts)", "full wins"]]
        made["paired_diff"] = export_table(pd_table, out_dir, "paired_diff",
                                           note=f"AULC of full minus the baseline on {short(PRIMARY)}, in "
                                                f"percentage points, paired by seed. {spread_note(n_seeds)}")
        pdiff.to_csv(out_dir / "paired_diff_all_tests.csv", index=False)

    R = int(al["round"].max())
    final_rows = al[al["round"] == R]
    final = mean_std(final_rows, ["strategy", "test_set"], "accuracy").merge(
        final_rows.groupby("strategy").n_labeled.max().reset_index(), on="strategy")
    fin_tab = aulc_wide(final)
    if not ceiling.empty:
        cs = mean_std(ceiling, ["strategy", "test_set"], "accuracy")
        fin_tab = pd.concat([fin_tab, aulc_wide(cs)], ignore_index=True)
    made["final_round"] = export_table(fin_tab, out_dir, "final_round",
                                       note=f"Accuracy (%) at the final round; ceiling = all labels. "
                                            f"{spread_note(n_seeds)}")

    # 3 per-condition final round
    made["per_condition"] = [plot_per_condition(final, ceiling, out_dir / "per_condition_final.png")]

    # 4, 5 Module 7 figures, re-plotted if their CSVs exist
    for name, mod, csv_name, fig_name in (("approx_ratio", "src.exp_approx", "exp_approx.csv", "approx_ratio.png"),
                                          ("runtime", "src.exp_runtime", "exp_runtime.csv", "runtime_scaling.png")):
        if (results_dir / csv_name).exists():
            import importlib
            importlib.import_module(mod).summarize_and_plot(results_dir / csv_name, out_dir / fig_name)
            made[name] = [out_dir / fig_name]
        else:
            log(f"skipped {fig_name}: {results_dir / csv_name} not found (run {mod})")

    # 6 selection time
    selections = [d for d in load_selections(results_dir) if d["strategy"] in set(al.strategy)]
    st = selection_time(selections, al)
    st_tab = pd.DataFrame({
        "strategy": st.strategy.map(lambda s: LABELS.get(s, s)),
        "select time (s)": st.select_time_s.map(lambda v: f"{v:.3f}" if pd.notna(v) else ""),
        "score time (s)": st.score_time_s.map(lambda v: f"{v:.0f}" if pd.notna(v) else "—"),
        "gain evals": st.gain_evals.map(lambda v: f"{v:,.0f}" if pd.notna(v) else "—"),
        "train time / round (s)": st.train_time_s.map(lambda v: f"{v:.0f}" if pd.notna(v) else ""),
    })
    made["selection_time"] = export_table(st_tab, out_dir, "selection_time")

    # 7 corrupted share (sanity check)
    manifest_path = data_dir / "manifest.json"
    if manifest_path.exists() and selections:
        pool = json.loads(manifest_path.read_text(encoding="utf-8"))["pool"]
        share = corrupted_share(selections, pool)
        share.to_csv(out_dir / "corrupted_share.csv", index=False)
        base = float(np.mean([p["type"] != "clean" for p in pool]))
        made["corrupted_share"] = [out_dir / "corrupted_share.csv",
                                   plot_corrupted_share(share, base, out_dir / "corrupted_share.png")]
    else:
        log(f"skipped corrupted share: needs {manifest_path} and selections")

    # 8 qualitative grid
    if images and (data_dir / "images.npy").exists():
        p = plot_qualitative(results_dir, data_dir, out_dir / "qualitative_grid.png", seed=int(seeds[0]))
        if p:
            made["qualitative"] = [p]
    elif images:
        log(f"skipped qualitative grid: {data_dir / 'images.npy'} not found")

    # console summary
    log(f"\nAULC on {PRIMARY} (%). {spread_note(n_seeds).replace('±', '+/-')}")
    prim = summary[summary.test_set == PRIMARY].sort_values("mean", ascending=False)
    for _, r in prim.iterrows():
        log(f"  {LABELS.get(r.strategy, r.strategy):18s} "
            f"{fmt_stat(r['mean'], r['std'], int(r.n), r.lo, r.hi, pm='+/-'):>18s}")
    if not pdiff.empty:
        log(f"full minus each baseline, AULC on {PRIMARY} (percentage points):")
        for _, r in pdiff[pdiff.test_set == PRIMARY].iterrows():
            log(f"  vs {LABELS.get(r.baseline, r.baseline):18s} {fmt_stat(r.mean_diff, r.std_diff, int(r.n), r.lo_diff, r.hi_diff, digits=2, pm='+/-'):>20s}"
                f"   full better in {r.wins}/{r.n} seeds")
    log(f"\nsaved to {out_dir}: " + ", ".join(sorted({p.name for ps in made.values() for p in ps})))
    return made


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default="results")
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default=None, help="default: <results>/figures")
    parser.add_argument("--no-images", action="store_true")
    args = parser.parse_args()
    results = Path(args.results)
    analyze(results, Path(args.data), Path(args.out) if args.out else results / "figures", images=not args.no_images)


if __name__ == "__main__":
    main()
