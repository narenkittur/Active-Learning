"""One (strategy, seed) active-learning run, resumable (BUILD_PLAN Module 4).

    python -m src.al_loop --strategy random --seed 0 --config configs/tiny.yaml
    python -m src.al_loop --ceiling --seed 0                 # reference ceiling

Per round r = 0..R:
    train a fresh model on the labelled set -> evaluate on every test set
    if r < R: score the remaining pool (cached) -> strategy selects B -> oracle reveals labels
    write results/selected/{strategy}_s{seed}_r{r}.json, then the round's metrics rows

Outputs (under paths.results_dir):
    metrics/{strategy}_s{seed}.csv   one file per run, so parallel Colab sessions never write the
                                     same file; merge_metrics() combines them into metrics.csv
    selected/{strategy}_s{seed}_r{r}.json
    scores/{strategy}_s{seed}_r{r}.npz   (strategies that use scores)

Resuming: a round is complete when its metrics rows exist. Restarting the same command rebuilds
the labelled set from the saved selections (labels re-revealed through the oracle) and continues
with the first incomplete round. Training is deterministic, so a redone round gives the same result.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from src.data.datasets import ImageSet, build_test_sets, load_images, load_json
from src.data.oracle import Oracle
from src.model.net import build_model
from src.model.train import build_ceiling_train_set, build_train_set, evaluate_all, train
from src.scoring.scores import compute_scores, load_or_compute_scores, scores_path
from src.selection.baselines import coreset_select, random_select, topk_select
from src.selection.greedy import select_full
from src.utils.config import add_config_args, load_config
from src.utils.seed import derive_seed, make_rng

METRIC_FIELDS = ["strategy", "seed", "round", "n_labeled", "test_set", "accuracy", "macro_f1",
                 "train_time_s", "select_time_s", "score_time_s", "gain_evals"]
POOL_LIMIT_KEY, TEST_LIMIT_KEY = 77, 78  # namespaces for the fixed tiny-config subsets


# ---------------------------------------------------------------- strategies
@dataclass(frozen=True)
class Strategy:
    name: str
    aug: bool                 # corruption augmentation during training
    uses_scores: bool         # needs U / w / embeddings
    select: Callable          # (scores | None, n_candidates, budget, seed, cfg) -> (indices, gain_evals, diag)


def _random(scores, n, budget, seed, cfg):
    return random_select(n, budget, seed), None, {}


def _uncertainty(scores, n, budget, seed, cfg):
    return topk_select(scores["U"], budget), None, {}


def _instability(scores, n, budget, seed, cfg):
    return topk_select(scores["w"], budget), None, {}


def _coreset(scores, n, budget, seed, cfg):
    return coreset_select(scores["emb_pool"], scores["emb_labeled"], budget), None, {}


def _greedy_on_f(alpha_override=None):
    """`full` (and variants): greedy on the objective with the configured greedy variant."""
    def fn(scores, n, budget, seed, cfg):
        sel = cfg.selection
        res, diag = select_full(scores, budget, alpha=sel.alpha if alpha_override is None else alpha_override,
                                beta=sel.beta, center=sel.get("center", True), greedy=sel.greedy,
                                eps=sel.stochastic_eps, seed=seed)
        return res.indices, res.gain_evals, diag
    return fn


STRATEGIES: dict[str, Strategy] = {
    "random": Strategy("random", False, False, _random),
    "random_aug": Strategy("random_aug", True, False, _random),
    "uncertainty": Strategy("uncertainty", False, True, _uncertainty),
    "coreset": Strategy("coreset", False, True, _coreset),
    "instability_topk": Strategy("instability_topk", False, True, _instability),
    "full": Strategy("full", False, True, _greedy_on_f()),
    "full_aug": Strategy("full_aug", True, True, _greedy_on_f()),
    "coverage_only": Strategy("coverage_only", False, True, _greedy_on_f(alpha_override=0.0)),
}


# ---------------------------------------------------------------- file helpers (atomic writes)
def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def metrics_path(results_dir: Path, strategy: str, seed: int) -> Path:
    return results_dir / "metrics" / f"{strategy}_s{seed}.csv"


def selected_path(results_dir: Path, strategy: str, seed: int, round_: int) -> Path:
    return results_dir / "selected" / f"{strategy}_s{seed}_r{round_}.json"


def read_metrics(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def append_metrics(path: Path, rows: list[dict]) -> None:
    """Rewrite the run's CSV with the new rows appended (atomic: never a half-written file)."""
    existing = read_metrics(path)
    lines = [",".join(METRIC_FIELDS)]
    for row in existing + rows:
        lines.append(",".join("" if row.get(k) is None else str(row.get(k)) for k in METRIC_FIELDS))
    _write_text(path, "\n".join(lines) + "\n")


def completed_rounds(path: Path) -> set[int]:
    return {int(r["round"]) for r in read_metrics(path)}


def merge_metrics(results_dir: str | Path) -> Path:
    """Combine every metrics/*.csv into results_dir/metrics.csv."""
    results_dir = Path(results_dir)
    rows = []
    for p in sorted((results_dir / "metrics").glob("*.csv")):
        rows += read_metrics(p)
    out = results_dir / "metrics.csv"
    out.unlink(missing_ok=True)
    append_metrics(out, rows)
    return out


# ---------------------------------------------------------------- setup
def fixed_subset(n: int, limit: int | None, split_seed: int, key: int) -> np.ndarray:
    """A fixed random subset (same for every strategy and seed), or everything if limit is None."""
    if limit is None or limit >= n:
        return np.arange(n, dtype=np.int64)
    return np.sort(make_rng(derive_seed(split_seed, key)).choice(n, size=limit, replace=False))


def subset_imageset(ds: ImageSet, idx: np.ndarray) -> ImageSet:
    return ImageSet(ds.images, ds.rows[idx], [ds.specs[i] for i in idx],
                    None if ds.labels is None else ds.labels[idx], size=ds.size)


class Context:
    """Data shared by every round of a run."""

    def __init__(self, cfg, pretrained: bool = True):
        self.cfg = cfg
        self.pretrained = pretrained
        self.data_dir = Path(cfg.paths.data_dir)
        self.results_dir = Path(cfg.paths.results_dir)
        self.size = int(cfg.data.img_size)
        self.images = load_images(self.data_dir)
        splits = load_json(self.data_dir, "splits.json")
        self.manifest = load_json(self.data_dir, "manifest.json")
        self.num_classes = len(splits["classes"])
        self.pool_rows = np.asarray(splits["pool"], dtype=np.int64)
        self.oracle = Oracle.from_data_dir(self.data_dir)
        self.pool_positions = fixed_subset(len(self.pool_rows), cfg.al.get("pool_limit"),
                                           cfg.data.split_seed, POOL_LIMIT_KEY)
        tests = build_test_sets(self.data_dir, self.images)
        test_idx = fixed_subset(len(next(iter(tests.values()))), cfg.get("eval", {}).get("test_limit"),
                                cfg.data.split_seed, TEST_LIMIT_KEY)
        self.test_sets = {k: subset_imageset(v, test_idx) for k, v in tests.items()}
        for ds in self.test_sets.values():
            ds.size = self.size

    def pool_set(self, positions: np.ndarray) -> ImageSet:
        return ImageSet(self.images, self.pool_rows[positions], [self.manifest["pool"][p] for p in positions],
                        size=self.size)

    def train_set(self, positions: np.ndarray, labels: np.ndarray, aug: bool, seed: int) -> ImageSet:
        return build_train_set(self.data_dir, self.images, positions, labels, aug=aug, seed=seed,
                               corruption_aug_p=self.cfg.model.corruption_aug_p, size=self.size)

    def fresh_model(self, seed: int):
        return build_model(self.cfg.model.freeze, num_classes=self.num_classes, seed=seed,
                           pretrained=self.pretrained)


def _metric_rows(strategy, seed, round_, n_labeled, results, train_time, select_time, score_time, gain_evals):
    return [{"strategy": strategy, "seed": seed, "round": round_, "n_labeled": n_labeled, "test_set": name,
             "accuracy": f"{r['accuracy']:.6f}", "macro_f1": f"{r['macro_f1']:.6f}",
             "train_time_s": f"{train_time:.2f}", "select_time_s": None if select_time is None else f"{select_time:.4f}",
             "score_time_s": None if score_time is None else f"{score_time:.2f}", "gain_evals": gain_evals}
            for name, r in results.items()]


# ---------------------------------------------------------------- the loop
def run(cfg, strategy_name: str, seed: int, pretrained: bool = True, log=print) -> Path:
    if strategy_name not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy_name!r}; choose from {sorted(STRATEGIES)}")
    strategy = STRATEGIES[strategy_name]
    ctx = Context(cfg, pretrained)
    R, B = int(cfg.al.rounds), int(cfg.al.budget_per_round)
    mpath = metrics_path(ctx.results_dir, strategy_name, seed)
    done = completed_rounds(mpath)
    log(f"{strategy_name} seed {seed}: pool {len(ctx.pool_positions)}, B={B}, R={R}, freeze={cfg.model.freeze}"
        + (f" | resuming, rounds done: {sorted(done)}" if done else ""))

    labeled = np.zeros(0, dtype=np.int64)  # pool positions labelled so far, in selection order
    for r in range(R + 1):
        sel_file = selected_path(ctx.results_dir, strategy_name, seed, r)
        if r in done:
            if r < R:
                labeled = np.concatenate([labeled, json.loads(sel_file.read_text())["pool_positions"]])
            continue

        labels = ctx.oracle.reveal(labeled)  # labels of everything selected so far (logged)
        train_seed = derive_seed(seed, r)
        train_set = ctx.train_set(labeled, labels, strategy.aug, train_seed)
        n_labeled = len(train_set)
        log(f"\n[round {r}] training on {n_labeled} labelled images ({len(labeled)} selected from the pool)")
        model, train_time = train(ctx.fresh_model(train_seed), train_set, cfg.model, seed=train_seed, log=None)
        log(f"  trained in {train_time:.0f}s; evaluating ...")
        results = evaluate_all(model, ctx.test_sets)
        log("  " + "  ".join(f"{k.replace('test_', '')} {v['accuracy']:.3f}" for k, v in results.items()))

        select_time = score_time = gain_evals = None
        if r < R:
            if sel_file.exists():  # crashed after selecting but before writing metrics
                saved = json.loads(sel_file.read_text())
                picked = np.asarray(saved["pool_positions"], dtype=np.int64)
                select_time, score_time, gain_evals = saved["select_time_s"], saved["score_time_s"], saved["gain_evals"]
            else:
                candidates = np.setdiff1d(ctx.pool_positions, labeled)
                scores = None
                if strategy.uses_scores:
                    initial_and_labeled = ctx.train_set(labeled, labels, False, train_seed)
                    labeled_eval = ImageSet(ctx.images, initial_and_labeled.rows, initial_and_labeled.specs,
                                            size=ctx.size)
                    scores, score_time = load_or_compute_scores(
                        scores_path(ctx.results_dir, strategy_name, seed, r),
                        lambda: compute_scores(model, ctx.pool_set(candidates), labeled_eval, candidates), log=log)
                    if not np.array_equal(scores["pool_positions"], candidates):
                        raise RuntimeError("cached scores do not match the current candidates; delete the cache")
                    log(f"  scored {len(candidates)} candidates in {score_time:.0f}s")
                t0 = time.perf_counter()
                idx, gain_evals, diag = strategy.select(scores, len(candidates), B, derive_seed(seed, r, 1), cfg)
                select_time = time.perf_counter() - t0
                picked = candidates[np.asarray(idx, dtype=np.int64)]
                if len(np.unique(picked)) != B or np.isin(picked, labeled).any():
                    raise RuntimeError(f"{strategy_name} returned invalid indices")
                _write_text(sel_file, json.dumps({
                    "strategy": strategy_name, "seed": seed, "round": r, "pool_positions": picked.tolist(),
                    "select_time_s": select_time, "score_time_s": score_time, "gain_evals": gain_evals,
                    "diagnostics": diag}, indent=1))
                if diag:
                    log(f"  alpha {diag['alpha']:.5f} | coverage share {diag['coverage_share']:.1%} | "
                        f"overlap with top-{B} uncertainty {diag['overlap_top_u']}/{B} "
                        f"(chance {diag['overlap_chance']:.1f}) | {gain_evals} gain evals")
            n_corrupt = sum(ctx.manifest["pool"][p]["type"] != "clean" for p in picked)
            log(f"  selected {len(picked)} ({n_corrupt} corrupted in the manifest) in {select_time:.3f}s")
            ctx.oracle.reveal(picked)
            labeled = np.concatenate([labeled, picked])

        append_metrics(mpath, _metric_rows(strategy_name, seed, r, n_labeled, results, train_time,
                                           select_time, score_time, gain_evals))
    log(f"\ndone: {mpath}")
    return mpath


def run_ceiling(cfg, seed: int, pretrained: bool = True, log=print) -> Path:
    """Train on initial + the whole (limited) pool with true labels; one round of metrics."""
    ctx = Context(cfg, pretrained)
    mpath = metrics_path(ctx.results_dir, "ceiling", seed)
    if completed_rounds(mpath):
        log(f"ceiling seed {seed} already done: {mpath}")
        return mpath
    train_seed = derive_seed(seed, 0)
    ds = build_ceiling_train_set(ctx.data_dir, ctx.images, ctx.oracle, aug=False, seed=train_seed,
                                 corruption_aug_p=cfg.model.corruption_aug_p,
                                 pool_positions=ctx.pool_positions, size=ctx.size)
    log(f"ceiling seed {seed}: training on {len(ds)} images (freeze={cfg.model.freeze})")
    model, train_time = train(ctx.fresh_model(train_seed), ds, cfg.model, seed=train_seed, log=None)
    results = evaluate_all(model, ctx.test_sets, log=log)
    append_metrics(mpath, _metric_rows("ceiling", seed, 0, len(ds), results, train_time, None, None, None))
    return mpath


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    parser.add_argument("--strategy", choices=sorted(STRATEGIES))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--ceiling", action="store_true", help="run the reference ceiling instead")
    args = parser.parse_args()
    if bool(args.ceiling) == bool(args.strategy):
        parser.error("give exactly one of --strategy or --ceiling")
    cfg = load_config(args.config, args.set)
    if args.ceiling:
        run_ceiling(cfg, args.seed)
    else:
        run(cfg, args.strategy, args.seed)
    print(f"merged metrics: {merge_metrics(cfg.paths.results_dir)}")


if __name__ == "__main__":
    main()
