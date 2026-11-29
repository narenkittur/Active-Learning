"""Per-image scores fed to the selection algorithms (BUILD_PLAN Module 3).

Computed after each round's training, model in eval mode, on the remaining pool:
    probs[x]  softmax on the (manifest) image                         [N, C]
    U(x)      H(probs[x]) / log C                                     in [0, 1]
    w(x)      mean over the 9 PROBING perturbations p of KL(probs[x] || probs_p[x]),
              then divided by max_x w(x)                               in [0, 1]
    e(x)      512-d penultimate features, L2-normalised               [N, 512]
Plus L2-normalised embeddings of the currently labelled images (core-set, conditional objective).

Probing perturbations are applied ON TOP of the manifest image (the field image), with a
seed fixed per (pool row, perturbation): the same image always gets the same 9 versions,
whatever the strategy, seed or round.

Scores never contain labels. They are cached to results/scores/{strategy}_s{seed}_r{round}.npz.

Laptop check (trains on the initial 100 once, saves the model, scores a 300-image subset):
    python -m src.scoring.scores --n-pool 300
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data import corruptions as C
from src.data.datasets import ImageSet, build_pool_set, load_images, load_json, to_tensor
from src.model.net import forward_with_embeddings
from src.model.train import get_device, make_loader, predict
from src.utils.seed import derive_seed, make_rng

EPS = 1e-12
PROBE_KEY = 9001  # namespace for probing seeds; never change (it would change every w(x))
SCORE_KEYS = ("pool_positions", "probs", "U", "w", "w_raw", "emb_pool", "emb_labeled")


# ---------------------------------------------------------------- pure score functions
def normalized_entropy(probs: np.ndarray) -> np.ndarray:
    """H(p) / log C, in [0, 1]."""
    p = np.clip(probs, EPS, 1.0)
    h = -(probs * np.log(p)).sum(axis=1)
    return np.clip(h / np.log(probs.shape[1]), 0.0, 1.0)


def kl_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """KL(p || q) along the last axis, with clipping for numerical safety. Always >= 0."""
    p_c, q_c = np.clip(p, EPS, 1.0), np.clip(q, EPS, 1.0)
    return np.maximum((p * (np.log(p_c) - np.log(q_c))).sum(axis=-1), 0.0)


def normalize_by_max(x: np.ndarray) -> np.ndarray:
    m = float(x.max()) if x.size else 0.0
    return x / m if m > 0 else np.zeros_like(x)


def l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norms, EPS)).astype(np.float32)


def probe_seed(row: int, perturbation_id: int) -> int:
    return derive_seed(PROBE_KEY, int(row), int(perturbation_id))


# ---------------------------------------------------------------- probing dataset
class ProbedSet(Dataset):
    """Item i -> tensor [1 + 9, 3, H, W]: the manifest image, then its 9 probing perturbations."""

    def __init__(self, base: ImageSet):
        if base.train or base.corruption_aug_p > 0:
            raise ValueError("scoring needs a non-augmented dataset")
        self.base = base

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, i: int):
        img = self.base.image(i)
        row = int(self.base.rows[i])
        versions = [img] + [C.CORRUPTIONS[t](img, s, make_rng(probe_seed(row, k)))
                            for k, (t, s) in enumerate(C.PROBING)]
        return torch.stack([to_tensor(v) for v in versions]), i


# ---------------------------------------------------------------- scoring
@torch.no_grad()
def probe(model, pool_set: ImageSet, batch_items: int = 16, log=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (probs [N, C], probe probs [N, 9, C], raw embeddings [N, 512]) in one pass."""
    device = get_device()
    model.to(device).eval()
    n_versions = 1 + len(C.PROBING)
    probs, probe_probs, embs = [], [], []
    done, t0 = 0, time.perf_counter()
    for x, _ in make_loader(ProbedSet(pool_set), batch_items, shuffle=False):
        b = x.shape[0]
        logits, feats = forward_with_embeddings(model, x.flatten(0, 1).to(device))
        p = torch.softmax(logits.float(), dim=1).view(b, n_versions, -1).cpu().numpy()
        probs.append(p[:, 0])
        probe_probs.append(p[:, 1:])
        embs.append(feats.float().view(b, n_versions, -1)[:, 0].cpu().numpy())
        done += b
        if log and (done % (batch_items * 10) == 0 or done == len(pool_set)):
            rate = done / (time.perf_counter() - t0)
            log(f"  scored {done}/{len(pool_set)} pool images ({rate:.1f} img/s, "
                f"~{(len(pool_set) - done) / rate:.0f}s left)")
    return np.concatenate(probs), np.concatenate(probe_probs), np.concatenate(embs)


def compute_scores(model, pool_set: ImageSet, labeled_set: ImageSet | None, pool_positions,
                   batch_items: int = 16, log=None) -> dict[str, np.ndarray]:
    """All scores for the given pool items (+ embeddings of the labelled set).

    pool_positions: the pool indices (0..pool_size-1) of pool_set's items, stored alongside
    the scores so selectors' outputs can be mapped back to pool indices.
    """
    probs, probe_probs, emb = probe(model, pool_set, batch_items, log)
    w_raw = kl_divergence(probs[:, None, :], probe_probs).mean(axis=1)
    if labeled_set is not None and len(labeled_set):
        _, emb_lab = predict(model, labeled_set, return_embeddings=True)
        emb_lab = l2_normalize(emb_lab)
    else:
        emb_lab = np.zeros((0, emb.shape[1]), dtype=np.float32)
    return {
        "pool_positions": np.asarray(pool_positions, dtype=np.int64),
        "probs": probs.astype(np.float32),
        "U": normalized_entropy(probs).astype(np.float32),
        "w": normalize_by_max(w_raw).astype(np.float32),
        "w_raw": w_raw.astype(np.float32),
        "emb_pool": l2_normalize(emb),
        "emb_labeled": emb_lab,
    }


# ---------------------------------------------------------------- cache
def scores_path(results_dir: str | Path, strategy: str, seed: int, round_: int) -> Path:
    return Path(results_dir) / "scores" / f"{strategy}_s{seed}_r{round_}.npz"


def save_scores(path: str | Path, scores: dict[str, np.ndarray], **extra) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **scores, **{k: np.asarray(v) for k, v in extra.items()})
    tmp.replace(path)


def load_scores(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def load_or_compute_scores(path: str | Path, compute_fn, log=None, **extra) -> tuple[dict, float]:
    """Return (scores, seconds spent computing; 0.0 if loaded from the cache)."""
    path = Path(path)
    if path.exists():
        if log:
            log(f"  loaded cached scores {path}")
        return load_scores(path), 0.0
    t0 = time.perf_counter()
    scores = compute_fn()
    elapsed = time.perf_counter() - t0
    save_scores(path, scores, score_time_s=elapsed, **extra)
    return scores, elapsed


# ---------------------------------------------------------------- CLI: laptop sanity check
def main() -> None:
    from src.model.net import build_model
    from src.model.train import build_train_set, dev_checkpoint_path, load_model, save_model, train
    from src.utils.config import add_config_args, load_config

    parser = argparse.ArgumentParser(description="Score (a subset of) the pool with a round-0 model.")
    add_config_args(parser)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-pool", type=int, default=300, help="random subset of pool images to score (0 = all)")
    parser.add_argument("--retrain", action="store_true", help="ignore a saved model and train again")
    args = parser.parse_args()
    cfg = load_config(args.config, ["model.freeze=all", *args.set])
    data_dir, results_dir = Path(cfg.paths.data_dir), Path(cfg.paths.results_dir)
    images = load_images(data_dir)

    # 1. the round-0 model: load the saved one, or train on the initial 100 and save it
    ckpt = dev_checkpoint_path(results_dir, cfg.model.freeze, args.seed)
    labeled_train = build_train_set(data_dir, images, aug=False, seed=args.seed,
                                    corruption_aug_p=cfg.model.corruption_aug_p)
    if ckpt.exists() and not args.retrain:
        model, meta = load_model(ckpt)
        if meta.get("epochs") != cfg.model.epochs:
            raise SystemExit(f"saved model was trained for {meta.get('epochs')} epochs, config says "
                             f"{cfg.model.epochs}; pass --retrain")
        print(f"loaded saved model {ckpt} ({meta})")
    else:
        print(f"training on {len(labeled_train)} initial images (freeze={cfg.model.freeze}) ...")
        model = build_model(cfg.model.freeze, num_classes=len(load_json(data_dir, "splits.json")["classes"]),
                            seed=args.seed)
        model, t = train(model, labeled_train, cfg.model, seed=args.seed)
        save_model(model, ckpt, seed=args.seed, n_train=len(labeled_train), aug=False, epochs=cfg.model.epochs)
        print(f"trained in {t:.0f}s, saved to {ckpt}")

    # 2. score a random subset of the pool
    n_total = len(load_json(data_dir, "splits.json")["pool"])
    n = n_total if args.n_pool in (0, None) or args.n_pool >= n_total else args.n_pool
    positions = np.sort(make_rng(args.seed).choice(n_total, size=n, replace=False))
    pool_set = build_pool_set(data_dir, positions, images)
    labeled_eval = ImageSet(images, labeled_train.rows, labeled_train.specs)  # no augmentation
    print(f"scoring {n} pool images x 10 versions + {len(labeled_eval)} labelled embeddings ...")
    path = results_dir / "scores" / f"dev_{cfg.model.freeze}_e{cfg.model.epochs}_s{args.seed}_r0_n{n}.npz"
    if args.retrain and path.exists():
        path.unlink()  # scores from the old model are stale
    scores, secs = load_or_compute_scores(
        path, lambda: compute_scores(model, pool_set, labeled_eval, positions, log=print), log=print)
    print(f"{'computed' if secs else 'loaded'} {path}" + (f" in {secs:.0f}s" if secs else ""))

    # 3. sanity report
    U, w, e = scores["U"], scores["w"], scores["emb_pool"]
    norms = np.linalg.norm(np.concatenate([e, scores["emb_labeled"]]), axis=1)
    print(f"\nU   in [{U.min():.3f}, {U.max():.3f}]  mean {U.mean():.3f}")
    print(f"w   in [{w.min():.3f}, {w.max():.3f}]  mean {w.mean():.3f}")
    print(f"embedding norms in [{norms.min():.5f}, {norms.max():.5f}]  "
          f"pool {e.shape}, labelled {scores['emb_labeled'].shape}")
    specs = [load_json(data_dir, "manifest.json")["pool"][p] for p in positions]
    kinds = np.array([s["type"] for s in specs])
    corrupted = kinds != "clean"
    print(f"\nmean w   clean {w[~corrupted].mean():.3f} (n={(~corrupted).sum()})   "
          f"corrupted {w[corrupted].mean():.3f} (n={corrupted.sum()})")
    print(f"mean U   clean {U[~corrupted].mean():.3f}               corrupted {U[corrupted].mean():.3f}")
    for t in C.PROBING_TYPES:
        m = kinds == t
        if m.any():
            print(f"  {t:10s} mean w {w[m].mean():.3f}  mean U {U[m].mean():.3f}  (n={m.sum()})")
    verdict = "PASS" if w[corrupted].mean() > w[~corrupted].mean() else "FAIL"
    print(f"\nsanity check (corrupted images more unstable than clean): {verdict}")


if __name__ == "__main__":
    main()
