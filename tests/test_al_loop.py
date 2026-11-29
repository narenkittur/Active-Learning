"""End-to-end tests of the AL loop on a tiny fake dataset (random-weight model, 64x64 images)."""
import json

import numpy as np
import pytest

from src import al_loop
from src.data import corruptions as C
from src.utils.config import load_config
from src.utils.seed import make_rng

N_INIT, N_POOL, N_TEST, N_CLASSES = 6, 24, 8, 3
ROUNDS, BUDGET = 2, 3


@pytest.fixture
def cfg(tmp_path, default_config_path):
    data = tmp_path / "data"
    data.mkdir()
    n = N_INIT + N_POOL + N_TEST
    rng = make_rng(0)
    np.save(data / "images.npy", rng.integers(0, 256, size=(n, 64, 64, 3), dtype=np.uint8))
    np.save(data / "labels.npy", np.arange(n) % N_CLASSES)
    splits = {"classes": [f"c{i}" for i in range(N_CLASSES)],
              "initial_labeled": list(range(N_INIT)),
              "pool": list(range(N_INIT, N_INIT + N_POOL)),
              "test": list(range(N_INIT + N_POOL, n))}
    manifest = {"initial_labeled": [C.clean_spec()] * N_INIT,
                "pool": [C.make_spec("blur", 1, i) if i % 3 == 0 else C.clean_spec() for i in range(N_POOL)],
                "test_sets": {"test_clean": [C.clean_spec()] * N_TEST,
                              "test_mixed": [C.make_spec("occlusion", 2, i) for i in range(N_TEST)]}}
    (data / "splits.json").write_text(json.dumps(splits))
    (data / "manifest.json").write_text(json.dumps(manifest))
    return load_config(default_config_path, [
        f"paths.data_dir={data.as_posix()}", f"paths.results_dir={(tmp_path / 'results').as_posix()}",
        "data.img_size=64", "model.freeze=all", "model.epochs=1", "model.batch_size=4",
        f"al.rounds={ROUNDS}", f"al.budget_per_round={BUDGET}"])


def quiet(*_):
    pass


def run(cfg, strategy, seed=0):
    return al_loop.run(cfg, strategy, seed, pretrained=False, log=quiet)


@pytest.mark.parametrize("strategy", ["random", "random_aug", "uncertainty", "coreset", "instability_topk"])
def test_strategy_runs_end_to_end(cfg, strategy):
    mpath = run(cfg, strategy)
    rows = al_loop.read_metrics(mpath)
    assert len(rows) == (ROUNDS + 1) * 2  # rounds x test sets
    assert [int(r["n_labeled"]) for r in rows[::2]] == [N_INIT + BUDGET * r for r in range(ROUNDS + 1)]
    assert set(rows[0]) == set(al_loop.METRIC_FIELDS)
    picked = []
    for r in range(ROUNDS):
        sel = json.loads(al_loop.selected_path(al_loop.Path(cfg.paths.results_dir), strategy, 0, r).read_text())
        picked += sel["pool_positions"]
    assert len(picked) == len(set(picked)) == ROUNDS * BUDGET
    assert all(0 <= p < N_POOL for p in picked)
    scores_dir = al_loop.Path(cfg.paths.results_dir) / "scores"
    assert scores_dir.exists() == al_loop.STRATEGIES[strategy].uses_scores


def test_rerun_is_a_no_op(cfg):
    mpath = run(cfg, "uncertainty")
    before = mpath.read_text()
    run(cfg, "uncertainty")
    assert mpath.read_text() == before


@pytest.mark.parametrize("crash_after_selection", [False, True])
def test_resume_after_crash_reproduces_the_same_results(cfg, crash_after_selection):
    results = al_loop.Path(cfg.paths.results_dir)
    mpath = run(cfg, "uncertainty")
    full = al_loop.read_metrics(mpath)
    last_sel = al_loop.selected_path(results, "uncertainty", 0, ROUNDS - 1)
    sel_before = json.loads(last_sel.read_text())["pool_positions"]

    # Simulate a crash during round ROUNDS-1: drop that round's (and later) metrics rows.
    kept = [r for r in full if int(r["round"]) < ROUNDS - 1]
    mpath.unlink()
    al_loop.append_metrics(mpath, kept)
    if not crash_after_selection:
        last_sel.unlink()
        (results / "scores" / f"uncertainty_s0_r{ROUNDS - 1}.npz").unlink()

    run(cfg, "uncertainty")
    resumed = al_loop.read_metrics(mpath)
    assert len(resumed) == len(full)
    for a, b in zip(full, resumed):
        assert (a["round"], a["test_set"], a["n_labeled"], a["accuracy"], a["macro_f1"]) == \
               (b["round"], b["test_set"], b["n_labeled"], b["accuracy"], b["macro_f1"])
    assert json.loads(last_sel.read_text())["pool_positions"] == sel_before


def test_different_seeds_differ_for_random(cfg):
    run(cfg, "random", seed=0)
    run(cfg, "random", seed=1)
    results = al_loop.Path(cfg.paths.results_dir)
    a = json.loads(al_loop.selected_path(results, "random", 0, 0).read_text())["pool_positions"]
    b = json.loads(al_loop.selected_path(results, "random", 1, 0).read_text())["pool_positions"]
    assert a != b


@pytest.mark.parametrize("strategy", ["full", "full_aug", "coverage_only"])
def test_greedy_strategies_run_and_save_diagnostics(cfg, strategy):
    mpath = run(cfg, strategy)
    rows = al_loop.read_metrics(mpath)
    assert len(rows) == (ROUNDS + 1) * 2
    assert all(int(r["gain_evals"]) > 0 for r in rows if int(r["round"]) < ROUNDS)
    sel = json.loads(al_loop.selected_path(al_loop.Path(cfg.paths.results_dir), strategy, 0, 0).read_text())
    diag = sel["diagnostics"]
    assert {"alpha", "coverage_share", "overlap_top_u", "overlap_chance"} <= set(diag)
    if strategy == "coverage_only":
        assert diag["alpha"] == 0.0 and diag["coverage_share"] == pytest.approx(1.0)


def test_full_matches_select_full_on_the_cached_scores(cfg):
    """The loop's pick for `full` equals select_full on the same cached scores (no hidden state)."""
    from src.scoring.scores import load_scores, scores_path
    from src.selection.greedy import select_full
    run(cfg, "full")
    results = al_loop.Path(cfg.paths.results_dir)
    scores = load_scores(scores_path(results, "full", 0, 0))
    res, _ = select_full(scores, BUDGET, alpha=cfg.selection.alpha, beta=cfg.selection.beta,
                         greedy=cfg.selection.greedy)
    sel = json.loads(al_loop.selected_path(results, "full", 0, 0).read_text())
    assert sel["pool_positions"] == scores["pool_positions"][res.indices].tolist()


def test_ceiling_and_merge(cfg):
    mpath = al_loop.run_ceiling(cfg, 0, pretrained=False, log=quiet)
    rows = al_loop.read_metrics(mpath)
    assert len(rows) == 2 and all(int(r["n_labeled"]) == N_INIT + N_POOL for r in rows)
    run(cfg, "random")
    merged = al_loop.read_metrics(al_loop.merge_metrics(cfg.paths.results_dir))
    assert {r["strategy"] for r in merged} == {"ceiling", "random"}


def test_pool_and_test_limits(cfg, default_config_path):
    limited = load_config(default_config_path, [f"{k}={v}" for k, v in {
        "paths.data_dir": cfg.paths.data_dir, "paths.results_dir": cfg.paths.results_dir,
        "data.img_size": 64, "model.freeze": "all", "model.epochs": 1, "model.batch_size": 4,
        "al.rounds": 1, "al.budget_per_round": 2, "al.pool_limit": 10, "eval.test_limit": 5}.items()])
    ctx = al_loop.Context(limited, pretrained=False)
    assert len(ctx.pool_positions) == 10 and all(len(ds) == 5 for ds in ctx.test_sets.values())
    run(limited, "random")
    sel = json.loads(al_loop.selected_path(al_loop.Path(limited.paths.results_dir), "random", 0, 0).read_text())
    assert set(sel["pool_positions"]) <= set(ctx.pool_positions.tolist())


def test_min_steps_raises_epochs():
    from src.model.train import effective_epochs
    assert effective_epochs(15, 2, None) == 15
    assert effective_epochs(15, 2, 150) == 75
    assert effective_epochs(15, 10, 100) == 15
