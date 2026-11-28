"""Seed helpers. Every randomised function in this project takes an explicit seed or rng.

- make_rng(seed)          -> np.random.Generator (use this everywhere in NumPy code)
- derive_seed(*keys)      -> stable int seed from e.g. (run_seed, round) or (image_idx, perturbation_id)
- torch_generator(seed)   -> torch.Generator for DataLoader shuffling / sampling
- seed_everything(seed)   -> global torch/cuDNN seeding; call ONLY at a training entry point

Per-item randomness inside a Dataset (e.g. corruption augmentation) should use
make_rng(derive_seed(run_seed, epoch, item_index)) rather than any global state.
"""
from __future__ import annotations

import numpy as np


def make_rng(seed: int | np.random.Generator) -> np.random.Generator:
    """Return a NumPy Generator. Passing a Generator through returns it unchanged."""
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(int(seed))


def derive_seed(*keys: int) -> int:
    """Deterministically combine integer keys into one 32-bit seed (order matters).

    Stable across runs, platforms and Python versions (unlike hash()).
    """
    if not keys:
        raise ValueError("derive_seed needs at least one key")
    seq = np.random.SeedSequence([int(k) for k in keys])
    return int(seq.generate_state(1, dtype=np.uint32)[0])


def torch_generator(seed: int):
    """A seeded torch.Generator (for DataLoader(generator=...), torch.randperm, ...)."""
    import torch

    g = torch.Generator()
    g.manual_seed(int(seed))
    return g


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed torch's global RNGs and set cuDNN flags. For the training entry point only.

    NumPy and Python's `random` are deliberately NOT seeded globally: project code must
    use make_rng() instead of global state.
    """
    import torch

    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
