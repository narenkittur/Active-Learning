"""Training-recipe calibration (BUILD_PLAN Module 8, run once on Colab before the grid).

    python -m src.calibrate --config configs/default.yaml

Trains freeze=layer4 models at the smallest and largest labelled-set sizes of the AL loop
(100 = initial only; 600 = initial + 500 pool images chosen at random with seed 0) under a
few candidate recipes, and records how well each fits its training data.

Decision rule (fixed in advance; uses NO test data):
    choose the candidate with the fewest optimiser steps at size 100 whose final-epoch
    training loss is <= LOSS_TARGET at BOTH sizes. If none qualifies, choose the one with
    the lowest worst-case training loss.
Test accuracy (test_clean, test_mixed) is printed for information only.

Output: results/calibration.csv and a printed table + the chosen recipe as config overrides.
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from src.data.datasets import build_test_sets, load_images, load_json
from src.data.oracle import Oracle
from src.model.net import build_model
from src.model.train import build_train_set, evaluate_all, make_loader, train
from src.utils.config import add_config_args, load_config
from src.utils.seed import derive_seed, make_rng

LOSS_TARGET = 0.10
SIZES = (100, 600)
CANDIDATES = {  # name -> config overrides (everything else as in the config)
    "plan_15_epochs": [],
    "min_steps_150": ["model.min_steps=150"],
    "min_steps_300": ["model.min_steps=300"],
    "min_steps_300_lr_fc_3e-3": ["model.min_steps=300", "model.lr_fc=3.0e-3"],
}
FIELDS = ["candidate", "n_train", "steps", "epochs", "final_train_loss", "final_train_acc",
          "test_clean", "test_mixed", "train_time_s"]


def parse_epoch_line(line: str) -> tuple[int, float, float]:
    """(total epochs, loss, train acc) from a train() log line "  epoch  E/T  loss L  train acc A  (..)"."""
    return (int(line.split("/")[1].split()[0]), float(line.split("loss")[1].split()[0]),
            float(line.split("train acc")[1].split()[0]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    base = load_config(args.config, args.set)
    data_dir = Path(base.paths.data_dir)
    out = Path(args.out or Path(base.paths.results_dir) / "calibration.csv")
    images = load_images(data_dir)
    n_classes = len(load_json(data_dir, "splits.json")["classes"])
    oracle = Oracle.from_data_dir(data_dir)
    extra = np.sort(make_rng(derive_seed(args.seed, 4242)).choice(len(oracle), size=SIZES[1] - SIZES[0], replace=False))
    extra_labels = oracle.reveal(extra)  # calibration only; same 500 images for every candidate
    tests = build_test_sets(data_dir, images)
    tests = {k: tests[k] for k in ("test_clean", "test_mixed")}

    rows = []
    for name, overrides in CANDIDATES.items():
        cfg = load_config(args.config, [*args.set, *overrides])
        for n in SIZES:
            pos = extra if n > SIZES[0] else np.zeros(0, dtype=np.int64)
            labels = extra_labels if n > SIZES[0] else np.zeros(0, dtype=np.int64)
            ds = build_train_set(data_dir, images, pos, labels, aug=False, seed=args.seed,
                                 corruption_aug_p=cfg.model.corruption_aug_p, size=int(cfg.data.img_size))
            log_lines = []
            model, t = train(build_model(cfg.model.freeze, n_classes, seed=args.seed), ds, cfg.model,
                             seed=args.seed, log=log_lines.append)
            epochs, loss, acc = parse_epoch_line(log_lines[-1])
            steps = epochs * len(make_loader(ds, int(cfg.model.batch_size), shuffle=False))
            res = evaluate_all(model, tests)
            row = {"candidate": name, "n_train": len(ds), "steps": steps, "epochs": epochs,
                   "final_train_loss": loss, "final_train_acc": acc,
                   "test_clean": res["test_clean"]["accuracy"], "test_mixed": res["test_mixed"]["accuracy"],
                   "train_time_s": round(t, 1)}
            rows.append(row)
            print(f"{name:26s} n={len(ds):4d} steps={steps:4d} loss={loss:.3f} train_acc={acc:.3f} "
                  f"| clean={row['test_clean']:.3f} mixed={row['test_mixed']:.3f} | {t:.0f}s", flush=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)

    by = {}
    for r in rows:
        by.setdefault(r["candidate"], []).append(r)
    qualifying = [c for c, rs in by.items() if all(r["final_train_loss"] <= LOSS_TARGET for r in rs)]
    small_steps = {c: next(r["steps"] for r in rs if r["n_train"] == SIZES[0]) for c, rs in by.items()}
    if qualifying:
        choice = min(qualifying, key=lambda c: (small_steps[c], list(CANDIDATES).index(c)))
        reason = f"fewest steps among candidates with training loss <= {LOSS_TARGET} at both sizes"
    else:
        choice = min(by, key=lambda c: max(r["final_train_loss"] for r in by[c]))
        reason = f"no candidate reached loss <= {LOSS_TARGET}; lowest worst-case training loss"
    print(f"\nsaved {out}")
    print(f"CHOSEN: {choice}  ({reason})")
    print(f"config overrides: {CANDIDATES[choice] or '(none: the plan recipe)'}")


if __name__ == "__main__":
    main()
