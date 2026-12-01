"""Module 9: analysis numbers and an end-to-end run on a synthetic results folder."""
import json

import numpy as np
import pandas as pd
import pytest

from src import analyze as A
from src.al_loop import METRIC_FIELDS

ROUNDS, B, N0 = 2, 10, 20


# ---------------------------------------------------------------- AULC
def test_aulc_constant_curve_is_the_constant():
    assert A.aulc([100, 200, 300], [0.8, 0.8, 0.8]) == pytest.approx(0.8)


def test_aulc_linear_curve_is_the_midpoint_and_order_free():
    assert A.aulc([100, 300, 200], [0.6, 1.0, 0.8]) == pytest.approx(0.8)


def test_aulc_trapezoid_uneven_spacing():
    # area = (0.5+0.7)/2*100 + (0.7+0.9)/2*300 = 60 + 240 = 300; range 400
    assert A.aulc([100, 200, 500], [0.5, 0.7, 0.9]) == pytest.approx(0.75)


def test_aulc_single_point():
    assert A.aulc([100], [0.7]) == pytest.approx(0.7)


# ---------------------------------------------------------------- synthetic results
def metric_rows(strategy, seed, acc_by_round, ceiling=False):
    rows = []
    for r, acc in enumerate(acc_by_round):
        for t in A.TEST_SETS:
            rows.append({"strategy": strategy, "seed": seed, "round": r,
                         "n_labeled": 3100 if ceiling else N0 + B * r, "test_set": t,
                         "accuracy": acc, "macro_f1": acc - 0.01, "train_time_s": 10.0,
                         "select_time_s": "" if ceiling or r == len(acc_by_round) - 1 else 0.5,
                         "score_time_s": "", "gain_evals": ""})
    return rows


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=METRIC_FIELDS).to_csv(path, index=False)


@pytest.fixture
def results(tmp_path):
    res, data = tmp_path / "results", tmp_path / "data"
    curves = {"random": [0.6, 0.7, 0.8], "full": [0.6, 0.8, 0.85]}
    for s, accs in curves.items():
        for seed in (0, 1):
            write_csv(res / "metrics" / f"{s}_s{seed}.csv", metric_rows(s, seed, [a + 0.01 * seed for a in accs]))
            for r in range(ROUNDS):
                picks = list(range(r * B, (r + 1) * B)) if s == "random" else list(range(50 + r * B, 50 + (r + 1) * B))
                p = res / "selected" / f"{s}_s{seed}_r{r}.json"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps({"strategy": s, "seed": seed, "round": r, "pool_positions": picks,
                                         "select_time_s": 0.5, "score_time_s": 80.0 if s == "full" else None,
                                         "gain_evals": 1000 if s == "full" else None, "diagnostics": {}}))
        write_csv(res / "metrics" / "ceiling_s0.csv", metric_rows("ceiling", 0, [0.95], ceiling=True))
    # incomplete run: must be left out
    write_csv(res / "metrics" / "coreset_s0.csv", metric_rows("coreset", 0, [0.6, 0.7]))
    # manifest: pool positions 0..49 clean, 50..99 blur
    data.mkdir()
    pool = [{"type": "clean"}] * 50 + [{"type": "blur", "severity": 2, "seed": i} for i in range(50)]
    (data / "manifest.json").write_text(json.dumps({"pool": pool}))
    return res, data


def test_complete_runs_drops_partial(results):
    res, _ = results
    df = A.load_metrics(res)
    al, dropped = A.complete_runs(df[df.strategy != "ceiling"])
    assert set(al.strategy) == {"random", "full"}
    assert dropped == ["coreset seed 0 (2/3 rounds)"]


def test_aulc_summary_and_paired_diff(results):
    res, _ = results
    df = A.load_metrics(res)
    al, _ = A.complete_runs(df[df.strategy != "ceiling"])
    per_seed = A.aulc_per_seed(al)
    summ = A.mean_std(per_seed, ["strategy", "test_set"], "aulc").set_index(["strategy", "test_set"])
    # random seed 0: (0.65*10 + 0.75*10)/20 = 0.70; seed 1 = 0.71
    assert summ.loc[("random", "test_mixed"), "mean"] == pytest.approx(0.705)
    assert summ.loc[("random", "test_mixed"), "std"] == pytest.approx(np.std([0.70, 0.71], ddof=1))
    assert summ.loc[("random", "test_mixed"), "n"] == 2
    pdiff = A.paired_diff(per_seed).set_index(["baseline", "test_set"])
    # full: (0.7*10 + 0.825*10)/20 = 0.7625 -> diff 0.0625 in both seeds
    row = pdiff.loc[("random", "test_mixed")]
    assert row.mean_diff == pytest.approx(0.0625)
    assert row.wins == 2 and row.n == 2


def test_paired_diff_without_full_is_empty():
    per_seed = pd.DataFrame({"strategy": ["random"], "seed": [0], "test_set": ["test_mixed"], "aulc": [0.7]})
    assert A.paired_diff(per_seed).empty


def test_corrupted_share_counts_manifest_types():
    pool = [{"type": "clean"}, {"type": "blur"}, {"type": "occlusion"}, {"type": "brightness"}]
    share = A.corrupted_share([{"strategy": "full", "seed": 0, "round": 0, "pool_positions": [0, 1, 2, 2]}], pool)
    r = share.iloc[0]
    assert r.corrupted == pytest.approx(0.75)
    assert r.blur == pytest.approx(0.25) and r.occlusion == pytest.approx(0.5) and r.brightness == 0


def test_fmt_and_table_export(tmp_path):
    assert A.fmt_pm(0.8612, 0.0049) == "86.1 ± 0.5"
    assert A.fmt_pm(0.8612, np.nan) == "86.1"
    assert A.fmt_pm(np.nan, 0.1) == ""
    assert A.fmt_pm(0.5, 0.1, pm="+/-") == "50.0 +/- 10.0"
    table = pd.DataFrame({"strategy": ["instability_topk"], "mixed": ["86.1 ± 0.5"]})
    csv, md, tex = A.export_table(table, tmp_path, "t")
    assert pd.read_csv(csv).shape == (1, 2)
    assert md.read_text(encoding="utf-8").splitlines()[2] == "| instability_topk | 86.1 ± 0.5 |"
    t = tex.read_text(encoding="utf-8")
    assert r"instability\_topk" in t and r"$\pm$" in t and r"\toprule" in t


def test_fmt_stat_switches_on_number_of_seeds():
    assert A.fmt_stat(0.862, 0.005, 3, 0.85, 0.87) == "86.2 ± 0.5"
    assert A.fmt_stat(0.862, 0.005, 2, 0.859, 0.866) == "86.2 (85.9, 86.6)"
    assert A.fmt_stat(0.862, np.nan, 1, 0.862, 0.862) == "86.2"
    assert A.fmt_stat(np.nan, np.nan, 0, np.nan, np.nan) == ""
    assert "2 seeds" in A.spread_note(2) and "std" in A.spread_note(3)


def test_mean_std_reports_range():
    df = pd.DataFrame({"k": ["a", "a", "b"], "v": [0.2, 0.6, 0.5]})
    r = A.mean_std(df, ["k"], "v").set_index("k")
    assert r.loc["a", "lo"] == 0.2 and r.loc["a", "hi"] == 0.6 and r.loc["b", "n"] == 1


def test_ordered_keeps_plan_order_and_appends_unknown():
    assert A.ordered(["full", "zzz", "random"]) == ["random", "full", "zzz"]


def test_strategy_colors_are_distinct_and_cover_all():
    colors = A.strategy_colors()
    assert set(A.STRATEGY_ORDER) <= set(colors)
    assert len(set(colors.values())) == len(colors)


def test_analyze_end_to_end(results, tmp_path):
    res, data = results
    out = tmp_path / "figs"
    logs = []
    made = A.analyze(res, data, out, images=True, log=logs.append)  # no images.npy -> grid skipped
    for name in ("learning_curves.png", "learning_curves_demo.png", "aulc_table.csv", "aulc_table.md",
                 "aulc_table.tex", "aulc_per_seed.csv", "paired_diff.csv", "final_round.csv",
                 "per_condition_final.png", "selection_time.csv", "corrupted_share.csv", "corrupted_share.png"):
        assert (out / name).exists(), name
    assert "qualitative" not in made
    assert any("coreset seed 0" in line for line in logs)
    aulc = pd.read_csv(out / "aulc_table.csv")
    assert list(aulc.strategy) == ["Random", "Full (ours)"]
    assert aulc.set_index("strategy").loc["Random", "mixed"] == "70.5 (70.0, 71.0)"  # 2 seeds: seed values
    assert "two seed values" in (out / "aulc_table.md").read_text(encoding="utf-8")
    pdt = pd.read_csv(out / "paired_diff.csv")
    assert pdt.iloc[0]["full − baseline (AULC pts)"] == "6.25 (6.25, 6.25)" and pdt.iloc[0]["full wins"] == "2/2"
    final = pd.read_csv(out / "final_round.csv")
    assert final.strategy.iloc[-1] == "Ceiling" and final["mixed"].iloc[-1] == "95.0"
    share = pd.read_csv(out / "corrupted_share.csv").groupby("strategy").corrupted.mean()
    assert share["random"] == 0 and share["full"] == 1
    st = pd.read_csv(out / "selection_time.csv").set_index("strategy")
    assert st.loc["Full (ours)", "gain evals"] == "1,000"
