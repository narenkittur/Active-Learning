import numpy as np
import pytest

from src.data import corruptions as C
from src.data.datasets import ImageSet, base_augment, corruption_augment, random_resized_crop
from src.data.prepare import allocate, build_manifest, make_splits
from src.utils.seed import make_rng

ALL_CASES = [(t, s) for t in C.PROBING_TYPES for s in (1, 2, 3, 4)] + [("motion", 1), ("noise", 1)]
RANDOMISED = [c for c in ALL_CASES if c[0] != "blur"]  # blur has no randomness


@pytest.fixture(scope="module")
def img():
    # Textured, non-constant image so every corruption visibly changes it.
    rng = make_rng(123)
    base = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
    yy, xx = np.mgrid[0:224, 0:224]
    base[..., 0] = ((xx + yy) % 256).astype(np.uint8)
    return base


@pytest.mark.parametrize("ctype,sev", ALL_CASES)
def test_same_seed_same_output(img, ctype, sev):
    a = C.apply(img, C.make_spec(ctype, sev, 42))
    b = C.apply(img, C.make_spec(ctype, sev, 42))
    assert np.array_equal(a, b)


@pytest.mark.parametrize("ctype,sev", RANDOMISED)
def test_different_seeds_can_differ(img, ctype, sev):
    outs = {C.apply(img, C.make_spec(ctype, sev, s)).tobytes() for s in range(8)}
    assert len(outs) > 1


@pytest.mark.parametrize("ctype,sev", ALL_CASES)
def test_shape_dtype_and_changes_image(img, ctype, sev):
    out = C.apply(img, C.make_spec(ctype, sev, 7))
    assert out.shape == img.shape and out.dtype == np.uint8
    assert not np.array_equal(out, img)


def test_input_not_modified(img):
    before = img.copy()
    for ctype, sev in ALL_CASES:
        C.apply(img, C.make_spec(ctype, sev, 3))
    assert np.array_equal(img, before)


def test_clean_returns_copy(img):
    out = C.apply(img, C.clean_spec())
    assert np.array_equal(out, img) and out is not img


@pytest.mark.parametrize("sev", [1, 2, 3, 4])
def test_occlusion_area(sev):
    target = C.OCCLUSION_AREA[sev]
    for seed in range(50):
        top, left, h, w = C.occlusion_box((224, 224), sev, make_rng(seed))
        assert abs(h * w / 224**2 - target) <= 0.02
        assert 0 <= top and top + h <= 224 and 0 <= left and left + w <= 224


@pytest.mark.parametrize("sev", [1, 2, 3, 4])
def test_brightness_factors(sev):
    flat = np.full((8, 8, 3), 100, dtype=np.uint8)
    values = {int(C.brightness(flat, sev, make_rng(s))[0, 0, 0]) for s in range(30)}
    darken, brighten = C.BRIGHTNESS_FACTORS[sev]
    expected = {int(round(min(100 * darken, 255))), int(round(min(100 * brighten, 255)))}
    assert values == expected  # both directions occur, and only those


def test_blur_strength_increases_with_severity(img):
    detail = [np.abs(np.diff(C.gaussian_blur(img, s, make_rng(0)).astype(int), axis=1)).mean() for s in (1, 2, 3, 4)]
    assert detail == sorted(detail, reverse=True)


def test_noise_std():
    grey = np.full((224, 224, 3), 128, dtype=np.uint8)
    out = C.gaussian_noise(grey, 1, make_rng(0)).astype(np.float32) / 255
    assert abs(out.std() - C.NOISE_STD) < 0.005


def test_probing_excludes_held_out():
    assert len(C.PROBING) == 9
    assert all(t in C.PROBING_TYPES and s in (1, 2, 3) for t, s in C.PROBING)


def test_invalid_severity_raises(img):
    with pytest.raises(ValueError):
        C.brightness(img, 5, make_rng(0))
    with pytest.raises(ValueError):
        C.make_spec("fog", 1, 0)


# ------------------------------------------------ augmentation is seeded too
def test_augmentation_deterministic(img):
    a = base_augment(corruption_augment(img, make_rng(5), 1.0), make_rng(6), 224)
    b = base_augment(corruption_augment(img, make_rng(5), 1.0), make_rng(6), 224)
    assert np.array_equal(a, b) and a.shape == (224, 224, 3)
    assert random_resized_crop(img, make_rng(1), 224).shape == (224, 224, 3)


def test_imageset_deterministic_per_epoch(img):
    images = np.stack([img, img[::-1]])
    ds = ImageSet(images, [0, 1], [C.clean_spec(), C.make_spec("blur", 2, 0)], [3, 4],
                  train=True, corruption_aug_p=0.5, aug_seed=0)
    x0, y0 = ds[1]
    x1, _ = ds[1]
    assert y0 == 4 and x0.shape == (3, 224, 224)
    assert np.array_equal(x0.numpy(), x1.numpy())
    epochs = set()
    for e in range(5):
        ds.set_epoch(e)
        epochs.add(ds[1][0].numpy().tobytes())
    assert len(epochs) > 1  # augmentation changes across epochs


def test_eval_imageset_has_no_augmentation(img):
    ds = ImageSet(img[None], [0], [C.make_spec("occlusion", 2, 9)])
    x, y = ds[0]
    assert y == -1
    assert np.array_equal(ds.image(0), C.apply(img, C.make_spec("occlusion", 2, 9)))


# ------------------------------------------------ splits and manifest (no data needed)
def test_allocate_exact_and_proportional():
    counts = allocate(3000, np.array([2117, 990, 1899, 942, 1761, 1666, 1394, 5347, 363, 1581]))
    assert counts.sum() == 3000 and (counts > 0).all()


def test_make_splits_stratified_and_disjoint():
    sizes = [2127, 1000, 1909, 952, 1771, 1676, 1404, 5357, 373, 1591]
    s = make_splits(sizes, 10, 3000, 1000, seed=0)
    assert [len(s[k]) for k in ("initial_labeled", "pool", "test")] == [100, 3000, 1000]
    assert all(sum(c == k for c, _ in s["initial_labeled"]) == 10 for k in range(10))
    all_items = s["initial_labeled"] + s["pool"] + s["test"]
    assert len(set(all_items)) == len(all_items)  # disjoint
    assert s == make_splits(sizes, 10, 3000, 1000, seed=0)  # deterministic


def test_make_splits_shrinks_pool_when_class_too_small():
    s = make_splits([30, 30], 10, 100, 10, seed=0)
    assert len(s["pool"]) <= 30 and len(s["test"]) == 10


def test_manifest_fractions_and_determinism():
    m = build_manifest(100, 3000, 1000, 0.4, seed=0)
    assert m == build_manifest(100, 3000, 1000, 0.4, seed=0)
    assert sum(sp["type"] != "clean" for sp in m["pool"]) == 1200
    assert sum(sp["type"] != "clean" for sp in m["test_sets"]["test_mixed"]) == 400
    assert all(sp["type"] == "clean" for sp in m["initial_labeled"])
    probing = set(C.PROBING)
    assert all((sp["type"], sp["severity"]) in probing for sp in m["pool"] if sp["type"] != "clean")
    assert all(sp["severity"] == 4 for sp in m["test_sets"]["test_sev4"])
    assert len(m["test_sets"]) == 8 and all(len(v) == 1000 for v in m["test_sets"].values())
