import numpy as np
import pytest

from src.utils.seed import derive_seed, make_rng, seed_everything, torch_generator


def test_make_rng_is_deterministic():
    assert np.array_equal(make_rng(3).random(5), make_rng(3).random(5))
    assert not np.array_equal(make_rng(3).random(5), make_rng(4).random(5))


def test_make_rng_passes_generator_through():
    g = np.random.default_rng(0)
    assert make_rng(g) is g


def test_derive_seed_is_stable_and_order_sensitive():
    assert derive_seed(0, 1) == derive_seed(0, 1)
    assert derive_seed(0, 1) != derive_seed(1, 0)
    assert derive_seed(0, 1) != derive_seed(0, 2)
    assert 0 <= derive_seed(123, 456) < 2**32
    with pytest.raises(ValueError):
        derive_seed()


def test_derive_seed_known_value():
    # Guards against accidental changes to the derivation (which would silently change every run).
    assert derive_seed(0, 0) == int(np.random.SeedSequence([0, 0]).generate_state(1, dtype=np.uint32)[0])


def test_make_rng_does_not_touch_global_state():
    state = np.random.get_state()[1].copy()
    make_rng(5).random(10)
    assert np.array_equal(state, np.random.get_state()[1])


def test_torch_helpers():
    torch = pytest.importorskip("torch")
    a = torch.randperm(10, generator=torch_generator(1))
    b = torch.randperm(10, generator=torch_generator(1))
    assert torch.equal(a, b)
    seed_everything(7)
    x = torch.rand(3)
    seed_everything(7)
    assert torch.equal(x, torch.rand(3))
