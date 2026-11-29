"""Training and evaluation (BUILD_PLAN Module 2).

Quick laptop check (only the fc layer trains; evaluates test_clean + test_mixed):
    python -m src.model.train --set model.freeze=all --seed 0 --quick

Training settings are identical for every strategy: AdamW (fc lr 1e-3, layer4 lr 1e-4,
weight decay 1e-4), 15 epochs, batch 64, cosine schedule, no early stopping.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.data.datasets import (ImageSet, build_test_sets, load_images, load_json,
                               load_split_labels)
from src.model.net import build_model, forward_with_embeddings, set_train_mode
from src.utils.config import add_config_args, load_config
from src.utils.seed import seed_everything, torch_generator

QUICK_TEST_SETS = ("test_clean", "test_mixed")


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool, seed: int = 0) -> DataLoader:
    # num_workers=0: worker processes are slow to start on Windows and cost RAM; the per-item
    # augmentation is seeded by (seed, epoch, item), so results do not depend on workers anyway.
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0,
                      generator=torch_generator(seed) if shuffle else None,
                      pin_memory=torch.cuda.is_available())


# ---------------------------------------------------------------- training set
def build_train_set(data_dir: str | Path, images: np.ndarray, pool_positions=(), pool_labels=(),
                    *, aug: bool, seed: int, corruption_aug_p: float, size: int = 224) -> ImageSet:
    """Initial labelled set (clean) + selected pool items (manifest version, oracle labels).

    pool_positions are pool indices (0..pool_size-1); pool_labels must come from Oracle.reveal.
    aug=True turns on corruption augmentation (only the *_aug strategies).
    """
    splits, manifest = load_json(data_dir, "splits.json"), load_json(data_dir, "manifest.json")
    pos = np.asarray(pool_positions, dtype=np.int64)
    pool_labels = np.asarray(pool_labels, dtype=np.int64)
    if len(pos) != len(pool_labels):
        raise ValueError(f"{len(pos)} pool positions but {len(pool_labels)} labels")
    if len(np.unique(pos)) != len(pos):
        raise ValueError("duplicate pool positions in the training set")
    rows = np.concatenate([np.asarray(splits["initial_labeled"], dtype=np.int64),
                           np.asarray(splits["pool"], dtype=np.int64)[pos]])
    specs = list(manifest["initial_labeled"]) + [manifest["pool"][p] for p in pos]
    labels = np.concatenate([load_split_labels(data_dir, "initial_labeled"), pool_labels])
    return ImageSet(images, rows, specs, labels, train=True,
                    corruption_aug_p=corruption_aug_p if aug else 0.0, aug_seed=seed, size=size)


def build_ceiling_train_set(data_dir: str | Path, images: np.ndarray, oracle, *, aug: bool, seed: int,
                            corruption_aug_p: float, pool_positions=None, size: int = 224) -> ImageSet:
    """Reference ceiling: initial + the entire (possibly limited) pool with true labels via the oracle."""
    pos = np.arange(len(oracle)) if pool_positions is None else np.asarray(pool_positions, dtype=np.int64)
    return build_train_set(data_dir, images, pos, oracle.reveal(pos), aug=aug, seed=seed,
                           corruption_aug_p=corruption_aug_p, size=size)


def effective_epochs(epochs: int, steps_per_epoch: int, min_steps: int | None) -> int:
    """Epochs to run: the configured epochs, raised if needed to reach `min_steps` optimiser steps."""
    if not min_steps:
        return int(epochs)
    return max(int(epochs), -(-int(min_steps) // max(1, int(steps_per_epoch))))


# ---------------------------------------------------------------- training
def make_optimizer(model: nn.Module, mcfg) -> torch.optim.Optimizer:
    groups = [{"params": list(model.fc.parameters()), "lr": float(mcfg.lr_fc)}]
    if model.freeze_policy == "layer4":
        groups.append({"params": list(model.layer4.parameters()), "lr": float(mcfg.lr_layer4)})
    return torch.optim.AdamW(groups, weight_decay=float(mcfg.weight_decay))


def train(model: nn.Module, dataset: ImageSet, mcfg, seed: int,
          log: Callable[[str], None] | None = print) -> tuple[nn.Module, float]:
    """Train in place with the fixed recipe. Returns (model, wall-clock seconds)."""
    seed_everything(seed)
    device = get_device()
    model.to(device)
    batch_size = int(mcfg.batch_size)
    loader = make_loader(dataset, batch_size, shuffle=True, seed=seed)
    epochs = effective_epochs(mcfg.epochs, len(loader), mcfg.get("min_steps"))
    optimizer = make_optimizer(model, mcfg)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(loader))
    loss_fn = nn.CrossEntropyLoss()

    t0 = time.perf_counter()
    for epoch in range(epochs):
        dataset.set_epoch(epoch)
        set_train_mode(model)
        te = time.perf_counter()
        total_loss, correct, seen = 0.0, 0, 0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            seen += len(y)
        if log:
            log(f"  epoch {epoch + 1:2d}/{epochs}  loss {total_loss / seen:.3f}  "
                f"train acc {correct / seen:.3f}  ({time.perf_counter() - te:.1f}s)")
    model.eval()
    return model, time.perf_counter() - t0


# ---------------------------------------------------------------- inference / evaluation
@torch.no_grad()
def predict(model: nn.Module, dataset: Dataset, batch_size: int = 128,
            return_embeddings: bool = False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Softmax probabilities [N, C] (and raw 512-d embeddings [N, 512] if requested)."""
    device = get_device()
    model.to(device).eval()
    probs, embs = [], []
    for x, _ in make_loader(dataset, batch_size, shuffle=False):
        logits, feats = forward_with_embeddings(model, x.to(device))
        probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        if return_embeddings:
            embs.append(feats.float().cpu().numpy())
    probs = np.concatenate(probs)
    return (probs, np.concatenate(embs)) if return_embeddings else probs


def labels_of(dataset: Dataset) -> np.ndarray:
    if getattr(dataset, "labels", None) is not None:
        return np.asarray(dataset.labels)
    return np.array([int(dataset[i][1]) for i in range(len(dataset))])


def metrics_from_probs(probs: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    preds = probs.argmax(1)
    return {
        "accuracy": float((preds == labels).mean()),
        "macro_f1": float(f1_score(labels, preds, average="macro",
                                   labels=np.arange(probs.shape[1]), zero_division=0)),
    }


def evaluate(model: nn.Module, dataset: Dataset, batch_size: int = 128) -> dict[str, float]:
    labels = labels_of(dataset)
    if (labels < 0).any():
        raise ValueError("evaluate() needs a labelled dataset")
    return metrics_from_probs(predict(model, dataset, batch_size), labels)


def evaluate_all(model: nn.Module, test_sets: dict[str, Dataset], names=None,
                 log: Callable[[str], None] | None = None) -> dict[str, dict[str, float]]:
    results = {}
    for name in names or list(test_sets):
        t0 = time.perf_counter()
        results[name] = evaluate(model, test_sets[name])
        if log:
            r = results[name]
            log(f"  {name:16s} acc {r['accuracy']:.3f}  macro_f1 {r['macro_f1']:.3f}  ({time.perf_counter() - t0:.0f}s)")
    return results


# ---------------------------------------------------------------- checkpoints (local development only)
def save_model(model: nn.Module, path: str | Path, **meta) -> None:
    """Save weights + freeze policy (+ any metadata). For dev reuse; the AL loop always trains fresh."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"state_dict": model.state_dict(), "freeze": model.freeze_policy,
                "num_classes": model.fc.out_features, "meta": meta}, tmp)
    tmp.replace(path)


def load_model(path: str | Path) -> tuple[nn.Module, dict]:
    """Rebuild the architecture (no download needed) and load saved weights. Returns (model, meta)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ckpt["freeze"], num_classes=ckpt["num_classes"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt.get("meta", {})


def dev_checkpoint_path(results_dir: str | Path, freeze: str, seed: int) -> Path:
    return Path(results_dir) / "checkpoints" / f"dev_initial_{freeze}_s{seed}.pt"


# ---------------------------------------------------------------- CLI: standalone check on the initial 100
def main() -> None:
    parser = argparse.ArgumentParser(description="Train on the initial labelled set and evaluate.")
    add_config_args(parser)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quick", action="store_true", help="evaluate only test_clean and test_mixed")
    parser.add_argument("--aug", action="store_true", help="turn on corruption augmentation")
    parser.add_argument("--save", action="store_true",
                        help="save the trained model to results/checkpoints/ for reuse during development")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    data_dir = Path(cfg.paths.data_dir)

    images = load_images(data_dir)
    classes = load_json(data_dir, "splits.json")["classes"]
    train_set = build_train_set(data_dir, images, aug=args.aug, seed=args.seed,
                                corruption_aug_p=cfg.model.corruption_aug_p)
    print(f"device {get_device()} | freeze={cfg.model.freeze} | {len(train_set)} training images | "
          f"{cfg.model.epochs} epochs | seed {args.seed}")

    model = build_model(cfg.model.freeze, num_classes=len(classes), seed=args.seed)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable parameters: {n_train:,}")
    model, train_time = train(model, train_set, cfg.model, seed=args.seed)
    print(f"training took {train_time:.0f}s")
    if args.save:
        path = dev_checkpoint_path(cfg.paths.results_dir, cfg.model.freeze, args.seed)
        save_model(model, path, seed=args.seed, n_train=len(train_set), aug=args.aug, epochs=cfg.model.epochs)
        print(f"saved model to {path}")
    print("evaluating ...")

    test_sets = build_test_sets(data_dir, images)
    evaluate_all(model, test_sets, QUICK_TEST_SETS if args.quick else None, log=print)


if __name__ == "__main__":
    main()
