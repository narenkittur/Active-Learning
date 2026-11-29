"""Diagnostic for Module 3: does instability w(x) measure model fragility? (dev only)

Compares two round-0 models trained on the initial 100 (freeze=all):
  base    : the plan's recipe (15 epochs, lr_fc 1e-3)            -> results/checkpoints/dev_initial_all_s0.pt
  better  : diagnostic recipe (60 epochs, lr_fc 1e-2), NOT the plan -> results/checkpoints/diag_all_e60_lr0.01_s0.pt

On the same 300 pool images it reports three checks:
  1. plan's check : mean w, corrupted vs clean pool images
  2. fragility    : mean w, images the model gets wrong vs right (+ AUROC of w and of U for "wrong")
  3. headroom     : raw instability of corrupted images vs their own clean originals (same probe seeds)

Pool labels for check 2 come from the Oracle and are only printed here; they never reach selection.

    python -m src.scoring.diagnose
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from src.data import corruptions as C
from src.data.datasets import ImageSet, build_pool_set, build_test_sets, load_images, load_json
from src.data.oracle import Oracle
from src.model.net import build_model
from src.model.train import build_train_set, dev_checkpoint_path, evaluate, load_model, save_model, train
from src.scoring.scores import (compute_scores, kl_divergence, load_or_compute_scores, probe)
from src.utils.config import load_config
from src.utils.seed import make_rng

SEED, N_POOL = 0, 300
DATA, RESULTS = "data", "results"


def get_model(name, overrides, ckpt, images):
    cfg = load_config("configs/default.yaml", ["model.freeze=all", *overrides])
    if ckpt.exists():
        model, meta = load_model(ckpt)
        assert meta.get("epochs") == cfg.model.epochs, (ckpt, meta)
        print(f"[{name}] loaded {ckpt}")
        return model
    print(f"[{name}] training: epochs={cfg.model.epochs} lr_fc={cfg.model.lr_fc}")
    train_set = build_train_set(DATA, images, aug=False, seed=SEED, corruption_aug_p=0.5)
    model = build_model("all", num_classes=10, seed=SEED)
    model, t = train(model, train_set, cfg.model, seed=SEED)
    save_model(model, ckpt, seed=SEED, n_train=len(train_set), aug=False, epochs=cfg.model.epochs,
               lr_fc=cfg.model.lr_fc)
    print(f"[{name}] trained in {t:.0f}s, saved {ckpt}")
    return model


def report(name, model, images, positions, kinds, labels, test_clean):
    print(f"\n================ {name} ================")
    print(f"test_clean accuracy: {evaluate(model, test_clean)['accuracy']:.3f}")
    pool_set = build_pool_set(DATA, positions, images)
    labeled_train = build_train_set(DATA, images, aug=False, seed=SEED, corruption_aug_p=0.5)
    labeled_eval = ImageSet(images, labeled_train.rows, labeled_train.specs)
    path = f"{RESULTS}/scores/diag_{name}_s{SEED}_n{len(positions)}.npz"
    s, _ = load_or_compute_scores(path, lambda: compute_scores(model, pool_set, labeled_eval, positions))
    U, w, w_raw, probs = s["U"], s["w"], s["w_raw"], s["probs"]
    print(f"top-1 prob mean {probs.max(1).mean():.3f} | U mean {U.mean():.3f} [{U.min():.2f}, {U.max():.2f}]"
          f" | raw KL mean {w_raw.mean():.4f}")

    corrupted = kinds != "clean"
    print(f"\n1. plan's check   mean w  clean {w[~corrupted].mean():.3f}  corrupted {w[corrupted].mean():.3f}"
          f"  -> {'PASS' if w[corrupted].mean() > w[~corrupted].mean() else 'FAIL'}")
    for t in C.PROBING_TYPES:
        m = kinds == t
        print(f"     {t:10s} mean w {w[m].mean():.3f} (n={m.sum()})")

    wrong = probs.argmax(1) != labels
    auc_w = roc_auc_score(wrong, w) if 0 < wrong.sum() < len(wrong) else float("nan")
    auc_u = roc_auc_score(wrong, U) if 0 < wrong.sum() < len(wrong) else float("nan")
    print(f"\n2. fragility      pool accuracy {1 - wrong.mean():.3f} | mean w  right {w[~wrong].mean():.3f}"
          f"  wrong {w[wrong].mean():.3f}  -> {'PASS' if w[wrong].mean() > w[~wrong].mean() else 'FAIL'}")
    print(f"     AUROC for predicting 'wrong':  w {auc_w:.3f}   U {auc_u:.3f}   (0.5 = no signal)")

    idx = np.where(corrupted)[0]
    clean_twins = ImageSet(images, pool_set.rows[idx], [C.clean_spec()] * len(idx))
    p0, pp, _ = probe(model, clean_twins)
    w_raw_clean = kl_divergence(p0[:, None, :], pp).mean(axis=1)
    print(f"\n3. headroom       raw instability of the {len(idx)} corrupted images vs their clean originals")
    print(f"     corrupted version {w_raw[idx].mean():.4f}   clean original {w_raw_clean.mean():.4f}"
          f"   (corrupted lower in {np.mean(w_raw[idx] < w_raw_clean):.0%} of pairs)")
    for t in C.PROBING_TYPES:
        m = kinds[idx] == t
        print(f"     {t:10s} corrupted {w_raw[idx][m].mean():.4f}  clean original {w_raw_clean[m].mean():.4f}")


def main():
    images = load_images(DATA)
    n_total = len(load_json(DATA, "splits.json")["pool"])
    positions = np.sort(make_rng(SEED).choice(n_total, size=N_POOL, replace=False))  # same subset as before
    manifest = load_json(DATA, "manifest.json")["pool"]
    kinds = np.array([manifest[p]["type"] for p in positions])
    labels = Oracle.from_data_dir(DATA).reveal(positions)  # diagnostic only
    test_clean = build_test_sets(DATA, images)["test_clean"]

    base = get_model("base", [], dev_checkpoint_path(RESULTS, "all", SEED), images)
    better = get_model("better", ["model.epochs=60", "model.lr_fc=1.0e-2"],
                       __import__("pathlib").Path(RESULTS) / "checkpoints" / f"diag_all_e60_lr0.01_s{SEED}.pt", images)
    report("base", base, images, positions, kinds, labels, test_clean)
    report("better", better, images, positions, kinds, labels, test_clean)


if __name__ == "__main__":
    main()
