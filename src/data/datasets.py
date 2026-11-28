"""Torch datasets that apply manifest corruptions on load (BUILD_PLAN Module 1).

Per-item pipeline (all on uint8 until the last step):
    stored clean image
      -> manifest corruption (the item's fixed spec; may be 'clean')
      -> [train only, *_aug strategies] corruption augmentation: p=0.5 random PROBING corruption
      -> [train only] base augmentation: horizontal flip + RandomResizedCrop(224, scale 0.8-1.0)
      -> float tensor, ImageNet normalisation

Randomness for training augmentation comes from make_rng(derive_seed(aug_seed, epoch, item)),
so runs are reproducible regardless of DataLoader worker count. Call set_epoch() each epoch.

Labels: training sets get labels from the caller (initial labels + oracle reveals). Pool labels
are never loaded here: load_split_labels() refuses the pool; use the Oracle.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.data import corruptions as C
from src.utils.seed import derive_seed, make_rng

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
RRC_SCALE = (0.8, 1.0)
RRC_RATIO = (3 / 4, 4 / 3)


# ---------------------------------------------------------------- loading helpers
def load_images(data_dir: str | Path, mmap: bool = True) -> np.ndarray:
    return np.load(Path(data_dir) / "images.npy", mmap_mode="r" if mmap else None)


def load_json(data_dir: str | Path, name: str) -> dict:
    with open(Path(data_dir) / name, "r", encoding="utf-8") as f:
        return json.load(f)


def load_split_labels(data_dir: str | Path, split: str) -> np.ndarray:
    """Labels for 'initial_labeled' or 'test'. The pool is refused: use the Oracle."""
    if split == "pool":
        raise PermissionError("pool labels are only available through src.data.oracle.Oracle")
    if split not in ("initial_labeled", "test"):
        raise ValueError(f"unknown split {split!r}")
    splits = load_json(data_dir, "splits.json")
    return np.load(Path(data_dir) / "labels.npy")[np.asarray(splits[split], dtype=np.int64)]


# ---------------------------------------------------------------- transforms (uint8 in, uint8 out)
def random_resized_crop(img: np.ndarray, rng: np.random.Generator, size: int,
                        scale=RRC_SCALE, ratio=RRC_RATIO) -> np.ndarray:
    """torchvision-style RandomResizedCrop, driven by an explicit rng."""
    H, W = img.shape[:2]
    area = H * W
    log_ratio = (math.log(ratio[0]), math.log(ratio[1]))
    for _ in range(10):
        target = area * rng.uniform(*scale)
        aspect = math.exp(rng.uniform(*log_ratio))
        w = int(round(math.sqrt(target * aspect)))
        h = int(round(math.sqrt(target / aspect)))
        if 0 < w <= W and 0 < h <= H:
            top = int(rng.integers(0, H - h + 1))
            left = int(rng.integers(0, W - w + 1))
            break
    else:  # fallback: centre crop at the full image
        h, w, top, left = H, W, 0, 0
    crop = img[top:top + h, left:left + w]
    if crop.shape[:2] != (size, size):
        crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_LINEAR)
    return crop


def base_augment(img: np.ndarray, rng: np.random.Generator, size: int) -> np.ndarray:
    if rng.random() < 0.5:
        img = img[:, ::-1]
    return random_resized_crop(np.ascontiguousarray(img), rng, size)


def corruption_augment(img: np.ndarray, rng: np.random.Generator, p: float) -> np.ndarray:
    """With probability p apply a random PROBING corruption (never a held-out one)."""
    if rng.random() >= p:
        return img
    ctype, sev = C.PROBING[int(rng.integers(len(C.PROBING)))]
    return C.CORRUPTIONS[ctype](img, sev, rng)


def to_tensor(img: np.ndarray) -> torch.Tensor:
    """uint8 HxWx3 -> normalised float32 3xHxW."""
    x = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


# ---------------------------------------------------------------- dataset
class ImageSet(Dataset):
    """Items = rows of images.npy, each with its fixed corruption spec.

    Args:
        images: the full images array (memmap is fine).
        rows: row indices into `images`.
        specs: one manifest spec per row (same order as `rows`).
        labels: optional labels aligned with `rows`; -1 is returned if None.
        train: apply base augmentation (flip + RandomResizedCrop).
        corruption_aug_p: probability of corruption augmentation (0 for non-*_aug strategies).
        aug_seed: run seed for training augmentation (required if train).
    """

    def __init__(self, images: np.ndarray, rows, specs: list[dict], labels=None, *, train: bool = False,
                 corruption_aug_p: float = 0.0, aug_seed: int | None = None, size: int = 224):
        self.images = images
        self.rows = np.asarray(rows, dtype=np.int64)
        self.specs = list(specs)
        if len(self.specs) != len(self.rows):
            raise ValueError(f"{len(self.rows)} rows but {len(self.specs)} specs")
        self.labels = None if labels is None else np.asarray(labels, dtype=np.int64)
        if self.labels is not None and len(self.labels) != len(self.rows):
            raise ValueError(f"{len(self.rows)} rows but {len(self.labels)} labels")
        if (train or corruption_aug_p > 0) and aug_seed is None:
            raise ValueError("aug_seed is required for training augmentation")
        self.train = train
        self.corruption_aug_p = float(corruption_aug_p)
        self.aug_seed = aug_seed
        self.size = size
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.rows)

    def image(self, i: int) -> np.ndarray:
        """The uint8 image item i as seen in the field (manifest corruption applied, no augmentation)."""
        return C.apply(self.images[self.rows[i]], self.specs[i])

    def __getitem__(self, i: int):
        img = self.image(i)
        if self.train or self.corruption_aug_p > 0:
            rng = make_rng(derive_seed(self.aug_seed, self.epoch, int(self.rows[i])))
            if self.corruption_aug_p > 0:
                img = corruption_augment(img, rng, self.corruption_aug_p)
            if self.train:
                img = base_augment(img, rng, self.size)
        label = -1 if self.labels is None else int(self.labels[i])
        return to_tensor(img), label


# ---------------------------------------------------------------- convenience builders
def build_test_sets(data_dir: str | Path, images: np.ndarray | None = None) -> dict[str, ImageSet]:
    """All 8 evaluation sets, with test labels."""
    images = load_images(data_dir) if images is None else images
    splits, manifest = load_json(data_dir, "splits.json"), load_json(data_dir, "manifest.json")
    labels = load_split_labels(data_dir, "test")
    return {name: ImageSet(images, splits["test"], specs, labels)
            for name, specs in manifest["test_sets"].items()}


def build_pool_set(data_dir: str | Path, pool_positions=None, images: np.ndarray | None = None) -> ImageSet:
    """Unlabelled pool items (manifest version), for scoring. Positions are 0..pool_size-1."""
    images = load_images(data_dir) if images is None else images
    splits, manifest = load_json(data_dir, "splits.json"), load_json(data_dir, "manifest.json")
    pos = np.arange(len(splits["pool"])) if pool_positions is None else np.asarray(pool_positions, dtype=np.int64)
    rows = np.asarray(splits["pool"], dtype=np.int64)[pos]
    return ImageSet(images, rows, [manifest["pool"][p] for p in pos], labels=None)
