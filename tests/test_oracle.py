import ast
from pathlib import Path

import numpy as np
import pytest

from src.data.oracle import Oracle

SELECTION_DIR = Path(__file__).resolve().parents[1] / "src" / "selection"
FORBIDDEN_IMPORT_PREFIXES = ("src.data", "torch", "torchvision", "pandas")
FORBIDDEN_TEXT = ("labels.npy", "Oracle", "oracle", "reveal(", "load_split_labels", "splits.json", "manifest.json")


def test_reveal_returns_labels_and_logs():
    o = Oracle(np.array([5, 6, 7, 8]))
    assert o.reveal([2, 0]).tolist() == [7, 5]
    assert o.reveal(np.array([3])).tolist() == [8]
    assert o.query_log == [[2, 0], [3]]
    assert o.n_queries == 2 and o.n_revealed == 3


def test_reveal_out_of_range_raises():
    o = Oracle(np.arange(4))
    with pytest.raises(IndexError):
        o.reveal([4])
    with pytest.raises(IndexError):
        o.reveal([-1])


def test_labels_are_isolated_from_callers():
    src = np.array([1, 2, 3])
    o = Oracle(src)
    src[0] = 99  # changes to the caller's array must not leak in
    assert o.reveal([0]).tolist() == [1]
    out = o.reveal([1])
    out[0] = 42  # the returned array is a copy
    assert o.reveal([1]).tolist() == [2]
    # no public attribute exposes the label array
    public = {k: v for k, v in vars(o).items() if not k.startswith("_Oracle__")}
    assert not any(isinstance(v, np.ndarray) for v in public.values())


def test_pool_labels_refused_outside_oracle(tmp_path):
    from src.data.datasets import load_split_labels
    with pytest.raises(PermissionError):
        load_split_labels(tmp_path, "pool")


def test_selection_modules_never_touch_labels():
    """Static check: nothing in src/selection imports data/torch code or mentions label sources."""
    files = sorted(SELECTION_DIR.glob("*.py"))
    assert files, "src/selection should exist"
    for path in files:
        source = path.read_text(encoding="utf-8")
        for token in FORBIDDEN_TEXT:
            assert token not in source, f"{path.name} mentions {token!r}"
        for node in ast.walk(ast.parse(source)):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            for name in names:
                assert not name.startswith(FORBIDDEN_IMPORT_PREFIXES), f"{path.name} imports {name}"
