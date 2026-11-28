"""Download PlantVillage (tomato only), build fixed splits, save images + manifest.

    python -m src.data.prepare --config configs/default.yaml

Outputs in data/ (all gitignored):
    images.npy     uint8 [M, 224, 224, 3]; rows ordered initial | pool | test
    labels.npy     int64 [M]
    splits.json    classes, split indices into images.npy, source files, per-class counts
    manifest.json  per-image corruption spec for the pool and every test set

Source: the original, NON-augmented PlantVillage colour release
(github.com/spMohanty/PlantVillage-Dataset, raw/color). Only the 10 tomato folders are
checked out. Never use the "New Plant Diseases Dataset (Augmented)" version.

Splits are created ONCE (split_seed) and never regenerated: this script refuses to
overwrite an existing splits.json unless --force is given.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image

from src.data import corruptions as C
from src.utils.config import add_config_args, load_config
from src.utils.seed import derive_seed, make_rng

REPO_URL = "https://github.com/spMohanty/PlantVillage-Dataset.git"
COLOR_SUBDIR = Path("raw") / "color"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
RESIZE_TO = 256

# Stable ids used to derive per-set seeds (never reorder or reuse).
SET_IDS = {
    "split": 0,
    "pool": 1,
    "test_mixed": 2,
    "test_brightness": 3,
    "test_blur": 4,
    "test_occlusion": 5,
    "test_sev4": 6,
    "test_motion": 7,
    "test_noise": 8,
}
TEST_SETS = ("test_clean", "test_mixed", "test_brightness", "test_blur", "test_occlusion",
             "test_sev4", "test_motion", "test_noise")


# ---------------------------------------------------------------- download
def _git(args: list[str], cwd: Path | None = None) -> str:
    out = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)
    return out.stdout


def tomato_class_dirs_from_git(repo_dir: Path, crop: str) -> list[str]:
    listing = _git(["ls-tree", "-d", "--name-only", "HEAD", f"{COLOR_SUBDIR.as_posix()}/"], cwd=repo_dir)
    prefix = f"{crop.lower()}___"
    return sorted(d for d in listing.splitlines() if Path(d).name.lower().startswith(prefix))


def download(raw_dir: Path, crop: str) -> Path:
    """Sparse-clone the PlantVillage repo, checking out only the crop's colour folders."""
    if not (raw_dir / ".git").exists():
        raw_dir.parent.mkdir(parents=True, exist_ok=True)
        print(f"cloning {REPO_URL} (metadata only) -> {raw_dir}")
        _git(["clone", "--depth", "1", "--filter=blob:none", "--sparse", REPO_URL, str(raw_dir)])
    dirs = tomato_class_dirs_from_git(raw_dir, crop)
    if not dirs:
        raise RuntimeError(f"no {crop} folders found under {COLOR_SUBDIR} in {raw_dir}")
    missing = [d for d in dirs if not (raw_dir / d).is_dir()]
    if missing:
        print(f"checking out {len(dirs)} {crop} folders (this downloads the images) ...")
        t0 = time.time()
        _git(["sparse-checkout", "set", "--no-cone", *[f"/{d}/" for d in dirs]], cwd=raw_dir)
        print(f"  done in {time.time() - t0:.0f}s")
    return raw_dir / COLOR_SUBDIR


# ---------------------------------------------------------------- listing
def list_class_files(color_dir: Path, crop: str) -> tuple[list[str], list[list[Path]]]:
    """Return (class names, sorted file list per class). Class order = sorted folder names."""
    prefix = f"{crop.lower()}___"
    class_dirs = sorted((d for d in color_dir.iterdir() if d.is_dir() and d.name.lower().startswith(prefix)),
                        key=lambda d: d.name)  # plain string order, same on Windows and Linux
    if not class_dirs:
        raise RuntimeError(f"no {crop} class folders in {color_dir}")
    classes = [d.name for d in class_dirs]
    # Sort by the plain name string: Path ordering is case-insensitive on Windows but not on Linux.
    files = [sorted((p for p in d.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES), key=lambda p: p.name)
             for d in class_dirs]
    return classes, files


# ---------------------------------------------------------------- splits
def allocate(total: int, sizes: np.ndarray) -> np.ndarray:
    """Split `total` across classes proportionally to `sizes` (largest-remainder method)."""
    sizes = np.asarray(sizes, dtype=np.float64)
    if total > sizes.sum():
        raise ValueError(f"cannot allocate {total} from {int(sizes.sum())} available")
    exact = total * sizes / sizes.sum()
    counts = np.floor(exact).astype(np.int64)
    remainder = total - counts.sum()
    order = np.argsort(-(exact - counts), kind="stable")
    counts[order[:remainder]] += 1
    return counts


def make_splits(class_sizes: list[int], initial_per_class: int, pool_size: int, test_size: int,
                seed: int) -> dict[str, list[tuple[int, int]]]:
    """Stratified splits. Returns {split: [(class, index_within_class), ...]}.

    initial: exactly `initial_per_class` per class. pool and test: proportional to the
    images left in each class. If a class is too small, the pool is shrunk proportionally.
    """
    rng = make_rng(derive_seed(seed, SET_IDS["split"]))
    sizes = np.asarray(class_sizes, dtype=np.int64)
    if (sizes < initial_per_class).any():
        raise ValueError(f"a class has fewer than {initial_per_class} images: {sizes.tolist()}")
    remaining = sizes - initial_per_class
    test_counts = allocate(test_size, remaining)
    available = remaining - test_counts
    # Largest pool <= pool_size whose proportional allocation fits in every class.
    total = min(pool_size, int(available.sum()))
    pool_counts = allocate(total, remaining)
    while (pool_counts > available).any():
        total -= 1
        pool_counts = allocate(total, remaining)
    if total < pool_size:
        print(f"WARNING: pool reduced from {pool_size} to {total} so every class fits")

    out: dict[str, list[tuple[int, int]]] = {"initial_labeled": [], "pool": [], "test": []}
    for c, n in enumerate(sizes):
        perm = rng.permutation(n)
        a, b = initial_per_class, initial_per_class + pool_counts[c]
        out["initial_labeled"] += [(c, int(i)) for i in perm[:a]]
        out["pool"] += [(c, int(i)) for i in perm[a:b]]
        out["test"] += [(c, int(i)) for i in perm[b:b + test_counts[c]]]
    for name in out:  # shuffle so rows are not grouped by class
        order = rng.permutation(len(out[name]))
        out[name] = [out[name][i] for i in order]
    return out


# ---------------------------------------------------------------- images
def load_and_crop(path: Path, resize_to: int = RESIZE_TO, crop: int = 224) -> np.ndarray:
    """Resize the shorter side to `resize_to`, centre-crop `crop` x `crop`, return uint8 RGB."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        scale = resize_to / min(w, h)
        if scale != 1.0:
            im = im.resize((max(crop, round(w * scale)), max(crop, round(h * scale))), Image.BICUBIC)
        w, h = im.size
        left, top = (w - crop) // 2, (h - crop) // 2
        im = im.crop((left, top, left + crop, top + crop))
        return np.asarray(im, dtype=np.uint8)


# ---------------------------------------------------------------- manifest
def mixed_specs(n: int, corrupt_fraction: float, seed: int, set_name: str) -> list[dict]:
    """Exactly round(n * corrupt_fraction) items get a random probing (type, severity 1-3)."""
    sid = SET_IDS[set_name]
    rng = make_rng(derive_seed(seed, sid, 0))
    n_corrupt = int(round(n * corrupt_fraction))
    corrupt = np.zeros(n, dtype=bool)
    corrupt[rng.permutation(n)[:n_corrupt]] = True
    specs = []
    for i in range(n):
        if corrupt[i]:
            ctype = C.PROBING_TYPES[int(rng.integers(len(C.PROBING_TYPES)))]
            sev = int(rng.choice(C.PROBING_SEVERITIES))
            specs.append(C.make_spec(ctype, sev, derive_seed(seed, sid, 1, i)))
        else:
            specs.append(C.clean_spec())
    return specs


def fixed_specs(n: int, ctype: str, severity: int, seed: int, set_name: str) -> list[dict]:
    sid = SET_IDS[set_name]
    return [C.make_spec(ctype, severity, derive_seed(seed, sid, 1, i)) for i in range(n)]


def sev4_specs(n: int, seed: int) -> list[dict]:
    sid = SET_IDS["test_sev4"]
    rng = make_rng(derive_seed(seed, sid, 0))
    return [C.make_spec(C.PROBING_TYPES[int(rng.integers(len(C.PROBING_TYPES)))], C.HELD_OUT_SEVERITY,
                        derive_seed(seed, sid, 1, i)) for i in range(n)]


def build_manifest(n_initial: int, n_pool: int, n_test: int, corrupt_fraction: float, seed: int) -> dict:
    return {
        "corrupt_fraction": corrupt_fraction,
        "initial_labeled": [C.clean_spec() for _ in range(n_initial)],  # curated starting set: clean
        "pool": mixed_specs(n_pool, corrupt_fraction, seed, "pool"),
        "test_sets": {
            "test_clean": [C.clean_spec() for _ in range(n_test)],
            "test_mixed": mixed_specs(n_test, corrupt_fraction, seed, "test_mixed"),
            "test_brightness": fixed_specs(n_test, "brightness", 2, seed, "test_brightness"),
            "test_blur": fixed_specs(n_test, "blur", 2, seed, "test_blur"),
            "test_occlusion": fixed_specs(n_test, "occlusion", 2, seed, "test_occlusion"),
            "test_sev4": sev4_specs(n_test, seed),
            "test_motion": fixed_specs(n_test, "motion", 1, seed, "test_motion"),
            "test_noise": fixed_specs(n_test, "noise", 1, seed, "test_noise"),
        },
    }


# ---------------------------------------------------------------- main
def _write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    tmp.replace(path)


def summarize(classes: list[str], labels: np.ndarray, splits: dict, manifest: dict) -> None:
    short = [c.split("___", 1)[1][:22] for c in classes]
    print(f"\n{'class':24s}" + "".join(f"{s:>10s}" for s in ("initial", "pool", "test")))
    for c, name in enumerate(short):
        counts = [int((labels[np.asarray(splits[s])] == c).sum()) for s in ("initial_labeled", "pool", "test")]
        print(f"{name:24s}" + "".join(f"{n:>10d}" for n in counts))
    totals = [len(splits[s]) for s in ("initial_labeled", "pool", "test")]
    print(f"{'TOTAL':24s}" + "".join(f"{n:>10d}" for n in totals))
    pool = manifest["pool"]
    n_c = sum(s["type"] != "clean" for s in pool)
    print(f"\npool: {n_c}/{len(pool)} corrupted ({n_c / len(pool):.0%})", end="  ")
    for t in C.PROBING_TYPES:
        print(f"{t}={sum(s['type'] == t for s in pool)}", end=" ")
    print()


def prepare(cfg, raw_dir: Path, force: bool = False) -> None:
    data_dir = Path(cfg.paths.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    if (data_dir / "splits.json").exists() and not force:
        raise SystemExit(f"{data_dir / 'splits.json'} already exists; splits are fixed. Use --force to rebuild.")
    d = cfg.data

    color_dir = download(raw_dir, d.crop)
    classes, files = list_class_files(color_dir, d.crop)
    sizes = [len(f) for f in files]
    print(f"{len(classes)} classes, {sum(sizes)} images: " + ", ".join(map(str, sizes)))

    parts = make_splits(sizes, d.initial_per_class, d.pool_size, d.test_size, d.split_seed)
    ordered = parts["initial_labeled"] + parts["pool"] + parts["test"]
    n_init, n_pool, n_test = (len(parts[k]) for k in ("initial_labeled", "pool", "test"))

    images = np.lib.format.open_memmap(data_dir / "images.npy.tmp", mode="w+", dtype=np.uint8,
                                       shape=(len(ordered), d.img_size, d.img_size, 3))
    labels = np.empty(len(ordered), dtype=np.int64)
    sources = []
    t0 = time.time()
    for row, (c, i) in enumerate(ordered):
        images[row] = load_and_crop(files[c][i], crop=d.img_size)
        labels[row] = c
        sources.append(files[c][i].relative_to(color_dir).as_posix())
        if (row + 1) % 500 == 0:
            print(f"  processed {row + 1}/{len(ordered)} images ({time.time() - t0:.0f}s)")
    images.flush()
    del images
    (data_dir / "images.npy.tmp").replace(data_dir / "images.npy")
    np.save(data_dir / "labels.npy", labels)

    splits = {
        "split_seed": d.split_seed,
        "source": REPO_URL + " (raw/color)",
        "classes": classes,
        "class_sizes_available": dict(zip(classes, sizes)),
        "initial_labeled": list(range(0, n_init)),
        "pool": list(range(n_init, n_init + n_pool)),
        "test": list(range(n_init + n_pool, n_init + n_pool + n_test)),
        "source_files": sources,
    }
    manifest = build_manifest(n_init, n_pool, n_test, d.corrupt_fraction, d.split_seed)
    _write_json(data_dir / "manifest.json", manifest)
    _write_json(data_dir / "splits.json", splits)  # written last: its presence means "done"
    summarize(classes, labels, splits, manifest)
    print(f"\nsaved to {data_dir}/ in {time.time() - t0:.0f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    parser.add_argument("--raw-dir", default=None, help="where the PlantVillage repo is cloned (default: <data_dir>/raw_repo)")
    parser.add_argument("--force", action="store_true", help="rebuild even if splits.json exists")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    raw_dir = Path(args.raw_dir) if args.raw_dir else Path(cfg.paths.data_dir) / "raw_repo"
    prepare(cfg, raw_dir, force=args.force)


if __name__ == "__main__":
    main()
