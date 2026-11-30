"""List missing results for the experiment grid (BUILD_PLAN Module 8).

    python -m src.check_complete --config configs/default.yaml
    python -m src.check_complete --strategies random full --seeds 0     # e.g. the gate run

Expected: every (strategy, seed) has rounds 0..R, each with one row per test set, and every
seed has a ceiling row per test set. Exit code 1 if anything is missing.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.al_loop import merge_metrics, metrics_path, read_metrics
from src.utils.config import add_config_args, load_config

GRID = ["random", "random_aug", "uncertainty", "coreset", "instability_topk", "full"]
TEST_SETS = ["test_clean", "test_mixed", "test_brightness", "test_blur", "test_occlusion",
             "test_sev4", "test_motion", "test_noise"]


def missing(results_dir: Path, strategies, seeds, rounds: int, ceiling: bool = True) -> list[str]:
    out = []
    for seed in seeds:
        for s in strategies:
            rows = read_metrics(metrics_path(results_dir, s, seed))
            have = {(int(r["round"]), r["test_set"]) for r in rows}
            for r in range(rounds + 1):
                lacking = [t for t in TEST_SETS if (r, t) not in have]
                if lacking:
                    out.append(f"{s} seed {seed} round {r}: missing {len(lacking)} test sets"
                               if len(lacking) < len(TEST_SETS) else f"{s} seed {seed} round {r}")
        if ceiling:
            rows = read_metrics(metrics_path(results_dir, "ceiling", seed))
            if {r["test_set"] for r in rows} != set(TEST_SETS):
                out.append(f"ceiling seed {seed}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    parser.add_argument("--strategies", nargs="+", default=GRID)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--no-ceiling", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    results_dir = Path(cfg.paths.results_dir)
    seeds = args.seeds if args.seeds is not None else list(cfg.al.seeds)
    gaps = missing(results_dir, args.strategies, seeds, int(cfg.al.rounds), not args.no_ceiling)
    total = len(args.strategies) * len(seeds) * (int(cfg.al.rounds) + 1)
    if gaps:
        print(f"{len(gaps)} missing (of {total} strategy-seed-rounds{' + ceilings' if not args.no_ceiling else ''}):")
        for g in gaps:
            print("  -", g)
    else:
        print(f"complete: {total} strategy-seed-rounds{' + ceilings' if not args.no_ceiling else ''}")
        print(f"merged: {merge_metrics(results_dir)}")
    sys.exit(1 if gaps else 0)


if __name__ == "__main__":
    main()
