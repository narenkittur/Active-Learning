"""The oracle: the ONLY object that holds pool labels (BUILD_PLAN Module 1).

Selection strategies never see labels. The active-learning loop asks the oracle to
reveal the labels of the pool items a strategy selected; every query is logged.

Indices are pool positions (0 .. pool_size-1), the same indices selectors return.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class Oracle:
    def __init__(self, pool_labels: np.ndarray):
        labels = np.asarray(pool_labels)
        if labels.ndim != 1:
            raise ValueError("pool_labels must be 1-D")
        self.__labels = labels.copy()
        self.__labels.setflags(write=False)
        self._log: list[list[int]] = []

    @classmethod
    def from_data_dir(cls, data_dir: str | Path) -> "Oracle":
        """Build the oracle from data/labels.npy + data/splits.json."""
        data_dir = Path(data_dir)
        with open(data_dir / "splits.json", "r", encoding="utf-8") as f:
            splits = json.load(f)
        all_labels = np.load(data_dir / "labels.npy")
        return cls(all_labels[np.asarray(splits["pool"], dtype=np.int64)])

    def __len__(self) -> int:
        return len(self.__labels)

    def reveal(self, indices) -> np.ndarray:
        """Return labels for the given pool indices and log the query."""
        idx = np.asarray(indices, dtype=np.int64).ravel()
        if idx.size and (idx.min() < 0 or idx.max() >= len(self.__labels)):
            raise IndexError(f"pool indices must be in [0, {len(self.__labels)}), got min={idx.min()} max={idx.max()}")
        self._log.append(idx.tolist())
        return self.__labels[idx].copy()

    @property
    def query_log(self) -> list[list[int]]:
        """Every reveal() call, in order (copies)."""
        return [list(q) for q in self._log]

    @property
    def n_queries(self) -> int:
        return len(self._log)

    @property
    def n_revealed(self) -> int:
        """Number of distinct pool items revealed so far."""
        return len({i for q in self._log for i in q})

    def __repr__(self) -> str:  # never print labels
        return f"Oracle(pool_size={len(self)}, queries={self.n_queries}, revealed={self.n_revealed})"
