"""Deterministic image corruptions (BUILD_PLAN Module 1).

Every corruption has the signature  f(img_uint8, severity, rng) -> img_uint8  and is
deterministic given the rng seed. Images are HxWx3 uint8 RGB; outputs have the same
shape and dtype. Normalisation happens later, after corruption.

Probing corruptions (used for instability scoring and corruption augmentation):
    brightness, blur, occlusion  at severity 1-3
Held-out (never used for probing or augmentation):
    the same three types at severity 4, motion blur, gaussian noise
"""
from __future__ import annotations

import math
from typing import Callable

import cv2
import numpy as np

from src.utils.seed import make_rng

# ---------------------------------------------------------------- parameters
BRIGHTNESS_FACTORS = {  # severity -> (darken factor, brighten factor)
    1: (0.6, 1.4),
    2: (0.4, 1.7),
    3: (0.25, 2.0),
    4: (0.15, 2.4),
}
BLUR_SIGMA = {1: 1.0, 2: 2.0, 3: 3.0, 4: 4.0}         # Gaussian blur sigma in pixels
OCCLUSION_AREA = {1: 0.10, 2: 0.20, 3: 0.30, 4: 0.40}  # fraction of image area
OCCLUSION_GREY = 128
OCCLUSION_ASPECT_RANGE = (0.5, 2.0)                     # width / height of the rectangle
MOTION_KERNEL = 9
NOISE_STD = 0.08                                        # on the [0, 1] scale

PROBING_TYPES = ("brightness", "blur", "occlusion")
PROBING_SEVERITIES = (1, 2, 3)
HELD_OUT_SEVERITY = 4
PROBING: tuple[tuple[str, int], ...] = tuple(
    (t, s) for t in PROBING_TYPES for s in PROBING_SEVERITIES
)  # the 9 probing perturbations, in a fixed order


def _check(img: np.ndarray) -> None:
    if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"expected HxWx3 uint8 image, got {img.dtype} {img.shape}")


def _check_severity(severity: int, table: dict) -> None:
    if severity not in table:
        raise ValueError(f"severity must be one of {sorted(table)}, got {severity!r}")


# ---------------------------------------------------------------- corruptions
def brightness(img: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    """Scale pixel values; the rng picks darken or brighten (50/50)."""
    _check(img)
    _check_severity(severity, BRIGHTNESS_FACTORS)
    darken, brighten = BRIGHTNESS_FACTORS[severity]
    factor = darken if rng.random() < 0.5 else brighten
    return np.clip(img.astype(np.float32) * factor, 0, 255).round().astype(np.uint8)


def gaussian_blur(img: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    """Gaussian blur with sigma from BLUR_SIGMA. Deterministic; rng unused."""
    _check(img)
    _check_severity(severity, BLUR_SIGMA)
    sigma = BLUR_SIGMA[severity]
    ksize = 2 * math.ceil(3 * sigma) + 1  # covers +-3 sigma
    return cv2.GaussianBlur(img, (ksize, ksize), sigmaX=sigma, sigmaY=sigma,
                            borderType=cv2.BORDER_REFLECT_101)


def occlusion_box(shape: tuple[int, int], severity: int, rng: np.random.Generator) -> tuple[int, int, int, int]:
    """Return (top, left, height, width) of the occluding rectangle."""
    _check_severity(severity, OCCLUSION_AREA)
    H, W = shape
    area = OCCLUSION_AREA[severity] * H * W
    aspect = rng.uniform(*OCCLUSION_ASPECT_RANGE)  # width / height
    h = int(round(math.sqrt(area / aspect)))
    w = int(round(math.sqrt(area * aspect)))
    # Keep the area right if one side would overflow the image.
    if h > H:
        h, w = H, int(round(area / H))
    if w > W:
        w, h = W, int(round(area / W))
    h, w = max(1, min(h, H)), max(1, min(w, W))
    top = int(rng.integers(0, H - h + 1))
    left = int(rng.integers(0, W - w + 1))
    return top, left, h, w


def occlusion(img: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    """Grey rectangle covering OCCLUSION_AREA[severity] of the image at a random position."""
    _check(img)
    top, left, h, w = occlusion_box(img.shape[:2], severity, rng)
    out = img.copy()
    out[top:top + h, left:left + w] = OCCLUSION_GREY
    return out


def motion_blur(img: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    """Line kernel of length MOTION_KERNEL at a random angle. Held-out only; severity ignored."""
    _check(img)
    k = MOTION_KERNEL
    angle = rng.uniform(0.0, 180.0)
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D(((k - 1) / 2.0, (k - 1) / 2.0), angle, 1.0)
    kernel = cv2.warpAffine(kernel, rot, (k, k))
    kernel /= kernel.sum()
    return cv2.filter2D(img, -1, kernel, borderType=cv2.BORDER_REFLECT_101)


def gaussian_noise(img: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    """Additive Gaussian noise, std NOISE_STD on the [0, 1] scale. Held-out only; severity ignored."""
    _check(img)
    x = img.astype(np.float32) / 255.0
    x = x + rng.normal(0.0, NOISE_STD, size=x.shape).astype(np.float32)
    return (np.clip(x, 0.0, 1.0) * 255.0).round().astype(np.uint8)


CORRUPTIONS: dict[str, Callable[[np.ndarray, int, np.random.Generator], np.ndarray]] = {
    "brightness": brightness,
    "blur": gaussian_blur,
    "occlusion": occlusion,
    "motion": motion_blur,
    "noise": gaussian_noise,
}


# ---------------------------------------------------------------- specs
def clean_spec() -> dict:
    return {"type": "clean"}


def make_spec(ctype: str, severity: int, seed: int) -> dict:
    if ctype not in CORRUPTIONS:
        raise ValueError(f"unknown corruption type {ctype!r}")
    return {"type": ctype, "severity": int(severity), "seed": int(seed)}


def apply(img: np.ndarray, spec: dict) -> np.ndarray:
    """Apply a manifest spec: {'type': 'clean'} or {'type', 'severity', 'seed'}.

    Always returns a new array (never a view of the stored image).
    """
    ctype = spec["type"]
    if ctype == "clean":
        return np.array(img, copy=True)
    fn = CORRUPTIONS[ctype]
    return fn(np.ascontiguousarray(img), int(spec.get("severity", 1)), make_rng(int(spec["seed"])))


# ---------------------------------------------------------------- visual check
def save_corruption_grid(images: np.ndarray, out_path, seed: int = 0) -> None:
    """Grid: for each sample image, a row per corruption type, columns = clean + sev 1-4."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pathlib import Path

    rows = [(t, list(range(1, 5))) for t in PROBING_TYPES] + [("motion", [1]), ("noise", [1])]
    n_img = len(images)
    fig, axes = plt.subplots(len(rows) * n_img, 5, figsize=(10, 2.1 * len(rows) * n_img))
    for i, img in enumerate(images):
        for r, (ctype, sevs) in enumerate(rows):
            ax_row = axes[i * len(rows) + r]
            ax_row[0].imshow(img)
            ax_row[0].set_title("clean", fontsize=8)
            for c in range(1, 5):
                ax = ax_row[c]
                if c - 1 < len(sevs):
                    sev = sevs[c - 1]
                    ax.imshow(apply(img, make_spec(ctype, sev, seed + 7 * c + r)))
                    label = f"{ctype} sev{sev}" + (" (held-out)" if sev == 4 or ctype in ("motion", "noise") else "")
                    ax.set_title(label, fontsize=8)
            for ax in ax_row:
                ax.axis("off")
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Save a grid of every corruption x severity.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out", default="results/figures/corruption_grid.png")
    parser.add_argument("--n", type=int, default=2, help="number of sample images")
    args = parser.parse_args()
    imgs = np.load(Path(args.data_dir) / "images.npy", mmap_mode="r")
    picks = make_rng(0).choice(len(imgs), size=args.n, replace=False)
    save_corruption_grid(np.asarray(imgs[np.sort(picks)]), args.out)
    print(f"saved {args.out}")
